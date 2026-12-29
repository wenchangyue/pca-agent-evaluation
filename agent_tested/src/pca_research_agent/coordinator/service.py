"""Read-only task-level state projection across authoritative child Stores."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.analysis.review import (
    AnalysisReviewService,
    normalize_analysis_review_payload,
)
from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError
from pca_research_agent.capabilities.registry import (
    CapabilityRegistry,
    CapabilityRegistryError,
)
from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.coordinator.execution import (
    CoordinatorExecutionError,
    WorkNodeExecutionReleaseBuilder,
    WorkNodeExecutionReleaseStore,
)
from pca_research_agent.coordinator.input_binding import (
    WorkNodeInputBindingError,
    WorkNodeInputBindingStore,
)
from pca_research_agent.coordinator.model_handoff import (
    ModelActionHandoffError,
    ResearchTaskModelActionStore,
    build_claim_direction_model_action_request,
    build_explicit_claim_model_action_request,
    build_host_model_action_source_binding,
    build_model_action_receipt,
    build_model_action_request,
    build_relevance_model_action_request,
    build_semantic_dispatch_model_action_request,
    build_task_completion_model_action_request,
    derive_model_independence_assurance,
    model_executor_identity,
    validate_semantic_dispatch_model_stage_receipts,
    validate_task_completion_model_stage_receipts,
    verify_model_action_request_binding,
)
from pca_research_agent.coordinator.models import (
    ActionOwner,
    ControlAction,
    ControlEvent,
    ControlEventKind,
    ControlState,
    CoordinatorPhase,
)
from pca_research_agent.coordinator.outcomes import (
    CoordinatorOutcomeError,
    ResearchTaskActionOutcomeStore,
    WorkNodeRetryDecisionStore,
    build_action_outcome,
    build_retry_decision,
)
from pca_research_agent.coordinator.route_a import RouteAAssessment, assess_route_a
from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
    ResearchTaskControlTransaction,
    control_event_sha256,
)
from pca_research_agent.coordinator.task_completion_actions import (
    HISTORICAL_COORDINATOR_CONTRACT_VERSION,
    M5_COORDINATOR_CONTRACT_VERSIONS,
    M5_EVIDENCE_COMPLETION_CONTRACT_VERSION,
    M5_F2_ACTIONS,
    M5_F2_MODEL_ACTIONS,
    M5_F3_ACTIONS,
    M5_F4_ACTIONS,
    M5_F4_MODEL_ACTIONS,
    M5_F4_SEQUENCE,
    M5_F5_ACTIONS,
    M5_ROUTE_A_CONTRACT_VERSIONS,
    M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS,
    M5_TASK_COMPLETION_ADOPTION_PERMISSIONS,
    M5_TASK_COMPLETION_CANCELLATION_PERMISSION,
    M5_TASK_COMPLETION_PERMISSION_BY_ACTION,
    M5FocusedDeliveryScopeService,
    TaskCompletionActionError,
    TaskCompletionFrontierError,
    TaskCompletionModelActionCancellationStore,
    m5_f2_sequence,
    project_task_completion_frontier,
)
from pca_research_agent.coordinator.task_completion_decisions import (
    TaskCompletionDecisionError,
    TaskCompletionDecisionStore,
)
from pca_research_agent.decomposition.execution_constraints import (
    execution_constraint_block_message,
    requires_dataset_passport_verification,
)
from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionOrchestrationError,
    OpenAIDecompositionOrchestrator,
)
from pca_research_agent.decomposition.playbooks import PlaybookRegistry
from pca_research_agent.decomposition.store import (
    DECOMPOSITION_BUNDLE_ID_PATTERN,
    DecompositionBundleSourceType,
    TaskDecompositionBundle,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.dispatcher.binding import (
    SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR,
    SemanticDispatchBindingError,
    SemanticDispatchClassificationStore,
    semantic_classification_contract_sha256,
    semantic_dispatcher_identity,
    validate_semantic_classification_result,
)
from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DispatchRequest,
    DispatchStatus,
    InputMode,
    RequestKind,
)
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.claim_direction import (
    ClaimDirectionScreeningError,
    ClaimDirectionWorkflowStore,
    PubMedClaimDirectionWorkflow,
)
from pca_research_agent.evidence.entry import (
    EvidenceEntryCandidateError,
    EvidenceEntryEligibilityError,
    EvidenceEntryReviewError,
    evidence_entry_runtime_eligible_lanes,
)
from pca_research_agent.evidence.entry_store import (
    EvidenceEntryBundleStore,
    EvidenceEntryBundleStoreError,
)
from pca_research_agent.evidence.explicit_claim import (
    ExplicitClaimBindingError,
    ExplicitClaimBindingStore,
    PubMedExplicitClaimBindingWorkflow,
    explicit_claim_workflow_id,
)
from pca_research_agent.evidence.managed_claim_direction import (
    ClaimDirectionPreparationStore,
    ManagedClaimDirectionEntryStore,
    ManagedClaimDirectionError,
    build_managed_claim_direction_entry,
    claim_direction_batch_digest,
    inspect_claim_direction_inner_state,
    verify_inventory_replay_progression,
)
from pca_research_agent.evidence.managed_claim_direction_access import (
    CLAIM_DIRECTION_HOST_RUNTIME_CONTRACT_VERSION,
    CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS,
    CLAIM_DIRECTION_SUBSCRIPTION_HOST_CONFIRMATIONS,
    ClaimDirectionAccessError,
    ClaimDirectionAccessStore,
    build_claim_direction_execution_release,
    build_claim_direction_model_access_cancellation,
    build_claim_direction_model_access_decision,
)
from pca_research_agent.evidence.managed_claim_direction_attempts import (
    ClaimDirectionAttemptError,
    ClaimDirectionAttemptStore,
    build_claim_direction_attempt_authorization,
    inspect_claim_direction_attempt_host_assertion,
    validate_claim_direction_successful_attempt_host_assertion,
)
from pca_research_agent.evidence.managed_claim_direction_batch_contract import (
    ManagedClaimDirectionBatchContractError,
    build_claim_direction_batch_proposal_request,
    build_claim_direction_batch_review_request,
    claim_direction_batch_payload_metrics,
    load_managed_claim_direction_contexts,
    split_and_validate_claim_direction_batch_proposal,
    split_and_validate_claim_direction_batch_review,
    validate_claim_direction_batch_response_envelope,
)
from pca_research_agent.evidence.managed_claim_direction_failure import (
    CLAIM_DIRECTION_FAILURE_CONFIRMATIONS,
    ClaimDirectionFailureTerminalError,
    ClaimDirectionFailureTerminalStore,
    build_claim_direction_failure_terminal,
)
from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    ClaimDirectionHostRuntimeError,
    build_claim_direction_host_runtime_preflight,
    build_claim_direction_host_usage_report,
)
from pca_research_agent.evidence.managed_claim_direction_results import (
    ManagedClaimDirectionProposalBundleStore,
    ManagedClaimDirectionResultBundleStore,
    ManagedClaimDirectionResultError,
    build_claim_direction_result_researcher_decision,
    build_managed_claim_direction_proposal_bundle,
    build_managed_claim_direction_result_bundle,
)
from pca_research_agent.evidence.managed_explicit_claim import (
    ManagedExplicitClaimEntryStore,
    ManagedExplicitClaimError,
    build_managed_explicit_claim_entry,
)
from pca_research_agent.evidence.managed_explicit_claim_access import (
    EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS,
    ExplicitClaimAccessError,
    ExplicitClaimAccessStore,
    build_explicit_claim_execution_release,
    build_explicit_claim_model_access_cancellation,
    build_explicit_claim_model_access_decision,
)
from pca_research_agent.evidence.managed_explicit_claim_failure import (
    EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS,
    ExplicitClaimFailureTerminalError,
    ExplicitClaimFailureTerminalStore,
    build_explicit_claim_failure_terminal,
)
from pca_research_agent.evidence.managed_explicit_claim_results import (
    EXPLICIT_CLAIM_RESULT_CONFIRMATIONS,
    ManagedExplicitClaimBundleStore,
    ManagedExplicitClaimResultError,
    build_explicit_claim_result_researcher_decision,
    build_managed_explicit_claim_proposal_bundle,
    build_managed_explicit_claim_result_bundle,
)
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptError,
    EvidenceNetworkAttemptStore,
    build_evidence_network_attempt_context,
    derive_evidence_network_attempt_id,
)
from pca_research_agent.evidence.network_decision import (
    EVIDENCE_NETWORK_CONFIRMATIONS,
    EvidenceNetworkDecisionError,
    EvidenceNetworkDecisionStore,
    build_evidence_network_researcher_decision,
)
from pca_research_agent.evidence.network_execution import (
    EvidenceNetworkAdvanceState,
    EvidenceNetworkExecutionError,
    EvidenceNetworkExecutor,
    managed_pubmed_adapter,
)
from pca_research_agent.evidence.network_release import (
    EvidenceNetworkReleaseBundle,
    EvidenceNetworkReleaseError,
    EvidenceNetworkReleaseStore,
    build_evidence_network_execution_release,
)
from pca_research_agent.evidence.provenance import (
    capability_descriptor_sha256,
    capability_descriptor_snapshot,
)
from pca_research_agent.evidence.pubmed import (
    EvidenceConfigurationError,
    PubMedEUtilitiesAdapter,
)
from pca_research_agent.evidence.relevance import (
    PubMedRelevanceWorkflow,
    RelevanceScreeningError,
    RelevanceWorkflowStore,
    relevance_blind_review_model_request,
    relevance_proposal_model_request,
)
from pca_research_agent.evidence.relevance_access import (
    RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION,
    RELEVANCE_MODEL_ACCESS_CONFIRMATIONS,
    RelevanceAccessError,
    RelevanceAccessStore,
    RelevanceModelAccessAction,
    build_relevance_execution_release,
    build_relevance_model_access_cancellation,
    build_relevance_model_access_decision,
)
from pca_research_agent.evidence.relevance_blind_assessment import (
    RelevanceBlindAssessmentError,
    RelevanceBlindScientificAssessment,
    map_blind_assessment_to_scientific_review,
    validate_blind_assessment,
    verify_blind_review_host_authority,
)
from pca_research_agent.evidence.relevance_entry import (
    RelevanceEntryError,
    build_relevance_screening_entry,
)
from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryBundle,
    RelevanceScreeningEntryStore,
    RelevanceScreeningEntryStoreError,
)
from pca_research_agent.evidence.relevance_failure_terminal import (
    RELEVANCE_FAILURE_CONFIRMATIONS,
    RelevanceAttemptFailureTerminalBundle,
    RelevanceAttemptFailureTerminalError,
    RelevanceAttemptFailureTerminalStore,
    build_relevance_attempt_failure_terminal,
)
from pca_research_agent.evidence.relevance_models import (
    RelevanceAbstractSnapshot,
    RelevanceProposal,
    RelevanceScreeningManifest,
)
from pca_research_agent.evidence.relevance_proposal_bundle import (
    RelevanceProposalBundleError,
    RelevanceProposalBundleStore,
    build_relevance_proposal_bundle,
    normalize_relevance_host_assertion,
    normalize_relevance_proposal_host_assertion,
    verify_relevance_proposal_host_result_authority,
)
from pca_research_agent.evidence.relevance_result_bundle import (
    RelevanceResultBundleError,
    RelevanceResultBundleStore,
    RelevanceResultBundleStored,
    build_relevance_result_bundle,
)
from pca_research_agent.evidence.relevance_result_decision import (
    RelevanceResultAction,
    RelevanceResultDecisionError,
    RelevanceResultResearcherDecisionStore,
    build_relevance_result_researcher_decision,
)
from pca_research_agent.evidence.relevance_runtime_registry import (
    RelevanceRuntimeRegistry,
    RelevanceRuntimeRegistryError,
)
from pca_research_agent.evidence.relevance_source import (
    RelevanceEntrySourceError,
    verify_relevance_entry_source,
)
from pca_research_agent.evidence.runtime_registry import (
    EvidenceRuntimeRegistry,
    EvidenceRuntimeRegistryError,
)
from pca_research_agent.planning.executor import (
    AnalysisPlanExecutionError,
    AnalysisPlanExecutor,
)
from pca_research_agent.planning.focus import (
    FocusedExecutionDecisionAction,
    FocusedPlanCompiler,
    FocusedPlanError,
    focused_plan_runtime_blocking_execution_constraints,
    focused_plan_runtime_eligible_selections,
    research_question_graph_from_payload,
    scientific_review_from_payload,
)
from pca_research_agent.planning.focus_orchestration import (
    OpenAIFocusedPlanOrchestrationError,
    OpenAIFocusedPlanOrchestrator,
)
from pca_research_agent.planning.focus_store import (
    FOCUSED_PLAN_CANDIDATE_ID_PATTERN,
    FOCUSED_PLAN_REVIEW_RECEIPT_ID_PATTERN,
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
    FocusedPlanEntryStore,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeEvent,
    WorkNodeEventType,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from pca_research_agent.providers import OpenAIProviderConfig
from pca_research_agent.runtime.store_primitives import (
    canonical_json_bytes,
)
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicationError,
    ExecutionCoverageAdjudicator,
    ExecutionCoverageMatrixStore,
)
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalError,
    DeliveryScopeApprovalStore,
    DeliveryScopeApprovalWorkflow,
)
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochCapture,
    ExecutionCoverageEpochError,
    ExecutionCoverageEpochStore,
)
from pca_research_agent.task_completion.current_state import (
    ResearchTaskCompletionStateError,
    ResearchTaskCompletionStateResolver,
)
from pca_research_agent.task_completion.report_validation import (
    ResearchTaskReportSemanticError,
    research_task_report_id,
)
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflow,
    ResearchTaskReportWorkflowError,
    ResearchTaskReportWorkflowStore,
)
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputCapture,
    ResearchTaskReportWritingInputError,
    ResearchTaskReportWritingInputStore,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)
from pca_research_agent.task_completion.terminal import (
    ResearchTaskTerminalDecisionError,
    ResearchTaskTerminalDecisionWorkflow,
)

_COORDINATOR_PERMISSIONS = (
    "control_classify_request",
    "control_adopt_dispatch_classification",
    "control_advance_decompose",
    "control_advance_focus_select",
    "control_compile_focused_plan",
    "control_resume_interrupted_action",
    "control_execute_next_work_node",
    "control_finalize_work_node_review",
    "control_recover_interrupted_work_node_attempt",
    "control_decide_work_node_retry",
    "control_bind_dependent_work_node_inputs",
    "control_adopt_host_model_result",
    "control_prepare_evidence_entry",
    "control_adopt_evidence_entry",
    "control_decide_evidence_network_access",
    "control_execute_evidence_search_citation",
    "control_resume_evidence_network_attempt",
    "control_prepare_relevance_entry",
    "control_decide_relevance_model_access",
    "control_cancel_relevance_model_access",
    "control_execute_relevance_proposal",
    "control_adopt_relevance_proposal",
    "control_execute_relevance_scientific_review",
    "control_adopt_relevance_scientific_review",
    "control_record_relevance_attempt_failure",
    "control_decide_relevance_result",
    "control_prepare_explicit_claim_entry",
    "control_decide_explicit_claim_model_access",
    "control_cancel_explicit_claim_model_access",
    "control_execute_explicit_claim_proposal",
    "control_adopt_explicit_claim_proposal",
    "control_execute_explicit_claim_formulation_review",
    "control_adopt_explicit_claim_formulation_review",
    "control_record_explicit_claim_attempt_failure",
    "control_decide_explicit_claim_result",
    "control_prepare_claim_direction_entry",
    "control_decide_claim_direction_model_access",
    "control_cancel_claim_direction_model_access",
    "control_execute_claim_direction_batch_proposal",
    "control_adopt_claim_direction_batch_proposal",
    "control_execute_claim_direction_batch_review",
    "control_adopt_claim_direction_batch_review",
    "control_record_claim_direction_attempt_failure",
    "control_decide_claim_direction_result",
    *M5_TASK_COMPLETION_PERMISSION_BY_ACTION.values(),
    *M5_TASK_COMPLETION_ADOPTION_PERMISSIONS,
    M5_TASK_COMPLETION_CANCELLATION_PERMISSION,
)


class _DispatcherProtocol(Protocol):
    def dispatch(self, request: DispatchRequest) -> Any: ...

    def dispatch_bound_assessment(
        self,
        request: DispatchRequest,
        assessment: Any,
        *,
        minimum_automatic_decomposition_confidence: float = 0.80,
    ) -> Any: ...


class _DecompositionStoreProtocol(Protocol):
    def load(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
    ) -> Any: ...


class _FocusedEntryStoreProtocol(Protocol):
    def load_candidate(
        self,
        *,
        task_id: str,
        focused_plan_candidate_id: str,
    ) -> Any: ...

    def load_review(
        self,
        *,
        task_id: str,
        focused_plan_candidate_id: str,
        focused_plan_review_receipt_id: str,
    ) -> Any: ...


class _FocusedCompilationStoreProtocol(Protocol):
    def load(
        self,
        *,
        task_id: str,
        focused_plan_compilation_id: str,
    ) -> Any: ...

    def verify_current(self, bundle: Any) -> Any: ...

    def persist(self, result: Any) -> Any: ...


class _CompletionResolverProtocol(Protocol):
    def discover(self, *, task_id: str) -> dict[str, Any]: ...


FocusReadiness = Callable[[TaskDecompositionBundle], Mapping[str, Any]]
OrchestratorFactory = Callable[..., Any]


class _EvidenceNetworkAdapterFactory(Protocol):
    def __call__(
        self,
        *,
        runs_root: Path,
        release_bundle: EvidenceNetworkReleaseBundle,
    ) -> AbstractContextManager[PubMedEUtilitiesAdapter]: ...


class _ChildArtifactVerificationError(RuntimeError):
    pass


class ResearchTaskCoordinatorActionError(RuntimeError):
    """Raised when an advance request is stale, mismatched, or unauthorized."""


class ResearchTaskCoordinator:
    """Project one exact task frontier without mutating child workflow state."""

    def __init__(
        self,
        runs_root: Path,
        *,
        control_store: ResearchTaskControlStore | None = None,
        dispatcher: _DispatcherProtocol | None = None,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        decomposition_store: _DecompositionStoreProtocol | None = None,
        focused_entry_store: _FocusedEntryStoreProtocol | None = None,
        focused_compilation_store: _FocusedCompilationStoreProtocol | None = None,
        completion_resolver: _CompletionResolverProtocol | None = None,
        execution_release_builder: WorkNodeExecutionReleaseBuilder | None = None,
        execution_release_store: WorkNodeExecutionReleaseStore | None = None,
        plan_executor: AnalysisPlanExecutor | None = None,
        action_outcome_store: ResearchTaskActionOutcomeStore | None = None,
        retry_decision_store: WorkNodeRetryDecisionStore | None = None,
        input_binding_store: WorkNodeInputBindingStore | None = None,
        analysis_review_service: AnalysisReviewService | None = None,
        model_action_store: ResearchTaskModelActionStore | None = None,
        evidence_runtime_registry: EvidenceRuntimeRegistry | None = None,
        relevance_runtime_registry: RelevanceRuntimeRegistry | None = None,
        evidence_entry_store: EvidenceEntryBundleStore | None = None,
        evidence_network_decision_store: EvidenceNetworkDecisionStore | None = None,
        evidence_network_release_store: EvidenceNetworkReleaseStore | None = None,
        evidence_network_attempt_store: EvidenceNetworkAttemptStore | None = None,
        relevance_entry_store: RelevanceScreeningEntryStore | None = None,
        relevance_workflow_store: RelevanceWorkflowStore | None = None,
        relevance_access_store: RelevanceAccessStore | None = None,
        relevance_proposal_bundle_store: RelevanceProposalBundleStore | None = None,
        relevance_result_bundle_store: RelevanceResultBundleStore | None = None,
        relevance_failure_terminal_store: (RelevanceAttemptFailureTerminalStore | None) = None,
        relevance_result_decision_store: (RelevanceResultResearcherDecisionStore | None) = None,
        managed_explicit_claim_entry_store: (ManagedExplicitClaimEntryStore | None) = None,
        explicit_claim_access_store: ExplicitClaimAccessStore | None = None,
        managed_explicit_claim_bundle_store: (ManagedExplicitClaimBundleStore | None) = None,
        explicit_claim_failure_terminal_store: (ExplicitClaimFailureTerminalStore | None) = None,
        claim_direction_preparation_store: (ClaimDirectionPreparationStore | None) = None,
        managed_claim_direction_entry_store: (ManagedClaimDirectionEntryStore | None) = None,
        claim_direction_access_store: ClaimDirectionAccessStore | None = None,
        claim_direction_attempt_store: ClaimDirectionAttemptStore | None = None,
        claim_direction_proposal_bundle_store: (
            ManagedClaimDirectionProposalBundleStore | None
        ) = None,
        claim_direction_result_bundle_store: (ManagedClaimDirectionResultBundleStore | None) = None,
        claim_direction_failure_terminal_store: (ClaimDirectionFailureTerminalStore | None) = None,
        evidence_network_adapter_factory: _EvidenceNetworkAdapterFactory = (managed_pubmed_adapter),
        evidence_network_credential_status: Callable[[], Mapping[str, bool]] | None = None,
        focus_readiness: FocusReadiness | None = None,
        registry_path: Path | None = None,
        decomposition_orchestrator_factory: OrchestratorFactory = (OpenAIDecompositionOrchestrator),
        focused_orchestrator_factory: OrchestratorFactory = (OpenAIFocusedPlanOrchestrator),
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        if workflow_registry is not None and capability_registry is None:
            raise ResearchTaskCoordinatorActionError(
                "A custom AnalysisWorkflowRegistry requires its CapabilityRegistry"
            )
        self._control = control_store or ResearchTaskControlStore(self._runs_root)
        self._dispatcher = dispatcher or Dispatcher()
        self._capability_registry = capability_registry or CapabilityRegistry(
            playbook_registry_path=registry_path,
        )
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )
        self._decompositions = decomposition_store or TaskDecompositionBundleStore(self._runs_root)
        self._focused_entries = focused_entry_store or FocusedPlanEntryStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._focused_compilations = focused_compilation_store or FocusedPlanCompilationStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._completion = completion_resolver or ResearchTaskCompletionStateResolver(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._input_binding_store = input_binding_store or WorkNodeInputBindingStore(
            self._runs_root
        )
        self._execution_releases = execution_release_builder or WorkNodeExecutionReleaseBuilder(
            self._runs_root,
            control_store=self._control,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            completion_resolver=self._completion,  # type: ignore[arg-type]
            focused_compilation_store=self._focused_compilations,  # type: ignore[arg-type]
            input_binding_store=self._input_binding_store,
        )
        self._execution_release_store = execution_release_store or WorkNodeExecutionReleaseStore(
            self._runs_root
        )
        self._plan_execution_store = PlanExecutionStore(
            self._runs_root,
            now=now,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._plan_executor = plan_executor or AnalysisPlanExecutor(
            self._workflow_registry,
            self._capability_registry,
            now=now,
        )
        self._action_outcomes = action_outcome_store or ResearchTaskActionOutcomeStore(
            self._runs_root
        )
        self._retry_decisions = retry_decision_store or WorkNodeRetryDecisionStore(self._runs_root)
        self._analysis_reviews = analysis_review_service or AnalysisReviewService()
        self._model_actions = model_action_store or ResearchTaskModelActionStore(self._runs_root)
        self._semantic_dispatch = SemanticDispatchClassificationStore(self._runs_root)
        self._m5_focused_scope = M5FocusedDeliveryScopeService(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._m5_model_cancellations = TaskCompletionModelActionCancellationStore(self._runs_root)
        self._m5_decisions = TaskCompletionDecisionStore(self._runs_root)
        self._coverage_epochs = ExecutionCoverageEpochStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._coverage_epoch_capture = ExecutionCoverageEpochCapture(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            now=now,
        )
        self._coverage_matrices = ExecutionCoverageMatrixStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._coverage_adjudicator = ExecutionCoverageAdjudicator(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            now=now,
        )
        self._report_inputs = ResearchTaskReportWritingInputStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._report_input_capture = ResearchTaskReportWritingInputCapture(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            now=now,
        )
        self._report_workflow_store = ResearchTaskReportWorkflowStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._delivery_scope_contracts = DeliveryScopeContractStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            now=now,
        )
        self._delivery_scope_approval = DeliveryScopeApprovalWorkflow(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            now=now,
        )
        self._delivery_scope_approval_store = DeliveryScopeApprovalStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._evidence_runtime_registry = evidence_runtime_registry or EvidenceRuntimeRegistry(
            self._capability_registry
        )
        self._relevance_runtime_registry = relevance_runtime_registry or RelevanceRuntimeRegistry(
            self._capability_registry,
            evidence_runtime_registry=self._evidence_runtime_registry,
        )
        self._evidence_entries = evidence_entry_store or EvidenceEntryBundleStore(self._runs_root)
        self._evidence_network_decisions = (
            evidence_network_decision_store or EvidenceNetworkDecisionStore(self._runs_root)
        )
        self._evidence_network_releases = (
            evidence_network_release_store or EvidenceNetworkReleaseStore(self._runs_root)
        )
        self._evidence_network_attempts = (
            evidence_network_attempt_store or EvidenceNetworkAttemptStore(self._runs_root)
        )
        self._relevance_entries = relevance_entry_store or RelevanceScreeningEntryStore(
            self._runs_root
        )
        self._relevance_workflow_store = relevance_workflow_store or RelevanceWorkflowStore(
            self._runs_root
        )
        self._relevance_workflow = PubMedRelevanceWorkflow(
            evidence_store=EvidenceArtifactStore(self._runs_root),
            workflow_store=self._relevance_workflow_store,
        )
        self._relevance_access = relevance_access_store or RelevanceAccessStore(self._runs_root)
        self._relevance_proposals = relevance_proposal_bundle_store or RelevanceProposalBundleStore(
            self._runs_root
        )
        self._relevance_results = relevance_result_bundle_store or RelevanceResultBundleStore(
            self._runs_root
        )
        self._relevance_failure_terminals = (
            relevance_failure_terminal_store
            or RelevanceAttemptFailureTerminalStore(self._runs_root)
        )
        self._relevance_result_decisions = (
            relevance_result_decision_store
            or RelevanceResultResearcherDecisionStore(self._runs_root)
        )
        self._explicit_claim_entries = (
            managed_explicit_claim_entry_store or ManagedExplicitClaimEntryStore(self._runs_root)
        )
        self._explicit_claim_access = explicit_claim_access_store or ExplicitClaimAccessStore(
            self._runs_root
        )
        self._explicit_claim_bundles = (
            managed_explicit_claim_bundle_store or ManagedExplicitClaimBundleStore(self._runs_root)
        )
        self._explicit_claim_failure_terminals = (
            explicit_claim_failure_terminal_store
            or ExplicitClaimFailureTerminalStore(self._runs_root)
        )
        self._explicit_claim_workflow = PubMedExplicitClaimBindingWorkflow(
            runs_root=self._runs_root
        )
        self._explicit_claim_workflow_store = ExplicitClaimBindingStore(self._runs_root)
        self._claim_direction_preparations = (
            claim_direction_preparation_store or ClaimDirectionPreparationStore(self._runs_root)
        )
        self._claim_direction_entries = (
            managed_claim_direction_entry_store or ManagedClaimDirectionEntryStore(self._runs_root)
        )
        self._claim_direction_access = claim_direction_access_store or ClaimDirectionAccessStore(
            self._runs_root
        )
        self._claim_direction_attempts = (
            claim_direction_attempt_store or ClaimDirectionAttemptStore(self._runs_root)
        )
        self._claim_direction_proposals = (
            claim_direction_proposal_bundle_store
            or ManagedClaimDirectionProposalBundleStore(self._runs_root)
        )
        self._claim_direction_results = (
            claim_direction_result_bundle_store
            or ManagedClaimDirectionResultBundleStore(self._runs_root)
        )
        self._claim_direction_failure_terminals = (
            claim_direction_failure_terminal_store
            or ClaimDirectionFailureTerminalStore(self._runs_root)
        )
        self._claim_direction_workflow = PubMedClaimDirectionWorkflow(runs_root=self._runs_root)
        self._claim_direction_workflow_store = ClaimDirectionWorkflowStore(self._runs_root)
        self._evidence_network_adapter_factory = evidence_network_adapter_factory
        self._evidence_network_credential_status = (
            evidence_network_credential_status or _default_ncbi_credential_status
        )
        self._focus_readiness = focus_readiness or self._default_focus_readiness
        effective_registry_path = (
            registry_path
            if registry_path is not None
            else self._capability_registry.playbook_registry_path
        )
        self._registry_path = PlaybookRegistry(effective_registry_path).registry_path.resolve()
        if _playbook_registry_fingerprint(
            self._capability_registry.playbook_registry_path.resolve()
        ) != _playbook_registry_fingerprint(self._registry_path):
            raise ResearchTaskCoordinatorActionError(
                "Decomposition and Capability Registries must use the same Playbook Registry"
            )
        self._decomposition_orchestrator_factory = decomposition_orchestrator_factory
        self._focused_orchestrator_factory = focused_orchestrator_factory
        self._now = now or (lambda: datetime.now(UTC))

    def start(
        self,
        *,
        task_id: str,
        raw_request: str,
        input_mode: str = "TEXT",
        conversation_context: str = "RESEARCH_SESSION",
        coordinator_contract_version: str = HISTORICAL_COORDINATOR_CONTRACT_VERSION,
    ) -> dict[str, Any]:
        """Start one immutable task session and return its verified state."""

        self._control.start_session(
            task_id=task_id,
            raw_request=raw_request,
            input_mode=input_mode,
            conversation_context=conversation_context,
            coordinator_contract_version=coordinator_contract_version,
        )
        return self.inspect(task_id=task_id)

    def inspect(self, *, task_id: str) -> dict[str, Any]:
        """Return the current verified route; raise only for control trust failure."""

        with self._control.read_state(task_id) as state:
            return self._project_state(state)

    def prepare_research_task_model_action(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        action_type: ControlAction | str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist one exact Host request before any model-side child work."""

        try:
            requested_action = ControlAction(action_type)
        except ValueError as error:
            raise ResearchTaskCoordinatorActionError("Unsupported Host model action") from error
        if requested_action is ControlAction.CLASSIFY_REQUEST:
            return self._prepare_m5_semantic_dispatch_model_action(
                task_id=task_id,
                expected_control_revision=expected_control_revision,
                executor_assertion=executor_assertion,
            )
        if requested_action in M5_F2_MODEL_ACTIONS | M5_F4_MODEL_ACTIONS:
            return self._prepare_m5_f2_model_action(
                task_id=task_id,
                expected_control_revision=expected_control_revision,
                action=requested_action,
                executor_assertion=executor_assertion,
            )
        action = self._host_bootstrap_action(requested_action)
        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                pending = state.pending_action_intent
                if pending is not None and pending.schema_version == "4.0.0":
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    return self._recover_host_prepare(
                        state=state,
                        action=action,
                        executor_identity=executor_identity,
                    )
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                if pending is not None:
                    raise ResearchTaskCoordinatorActionError(
                        "A non-Host action intent is already pending"
                    )
                snapshot = self._project_state(state)
                expected_permission = {
                    ControlAction.DECOMPOSE: "control_advance_decompose",
                    ControlAction.FOCUS_SELECT: "control_advance_focus_select",
                }[action]
                if snapshot.get("next_action") != action.value or not snapshot["permissions"].get(
                    expected_permission, False
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize this Host model action"
                    )
                action_context = self._action_context(
                    state,
                    action=action,
                    decision_payload=None,
                )
                context_packet = self._host_context_packet(
                    state=state,
                    action=action,
                    action_context=action_context,
                )
                payload_sha256 = _payload_sha256(context_packet)
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=action,
                    payload_sha256=payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                request = build_model_action_request(
                    task_id=state.session.task_id,
                    control_session_id=state.session.control_session_id,
                    action_type=action,
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    action_predecessor_artifact=(
                        action_context["decomposition"].artifact_index_artifact
                        if action is ControlAction.FOCUS_SELECT
                        else action_context["semantic_dispatch_classification_artifact"]
                    ),
                    registry_identities=self._host_registry_identities(),
                    preexisting_result_ids=self._preexisting_host_result_ids(
                        task_id=state.session.task_id,
                        action=action,
                    ),
                    model_executor_identity_sha256=executor_identity,
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=action,
                    payload_sha256=payload_sha256,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                    model_action_request_artifact=request_artifact,
                )
                return self._host_prepare_result(
                    state=transaction.state(),
                    intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                    context_packet=context_packet,
                )
        except (
            ModelActionHandoffError,
            TaskDecompositionBundleStoreError,
            FocusedPlanCompilationStoreError,
            FocusedPlanError,
            CapabilityRegistryError,
            AnalysisWorkflowRegistryError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def adopt_research_task_model_action_result(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        action_type: ControlAction | str,
        action_key_sha256: str,
        child_result_id: str,
        stage_receipts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
        structured_result: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Adopt one exact Host child and append its deterministic receipt binding."""

        try:
            requested_action = ControlAction(action_type)
        except ValueError as error:
            raise ResearchTaskCoordinatorActionError("Unsupported Host model action") from error
        if requested_action is ControlAction.CLASSIFY_REQUEST:
            if child_result_id:
                raise ResearchTaskCoordinatorActionError(
                    "Semantic dispatch adoption derives its child identity from structured_result"
                )
            if structured_result is None:
                raise ResearchTaskCoordinatorActionError(
                    "Semantic dispatch adoption requires one structured_result"
                )
            return self._adopt_m5_semantic_dispatch_model_action_result(
                task_id=task_id,
                expected_control_revision=expected_control_revision,
                action_key_sha256=action_key_sha256,
                structured_result=structured_result,
                stage_receipts=stage_receipts,
            )
        if requested_action in M5_F2_MODEL_ACTIONS | M5_F4_MODEL_ACTIONS:
            if child_result_id:
                raise ResearchTaskCoordinatorActionError(
                    "M5 adoption derives its child identity from structured_result"
                )
            if structured_result is None:
                raise ResearchTaskCoordinatorActionError(
                    "M5 adoption requires one structured_result"
                )
            return self._adopt_m5_f2_model_action_result(
                task_id=task_id,
                expected_control_revision=expected_control_revision,
                action=requested_action,
                action_key_sha256=action_key_sha256,
                structured_result=structured_result,
                stage_receipts=stage_receipts,
            )
        if structured_result is not None:
            raise ResearchTaskCoordinatorActionError(
                "Historical Host adoption does not accept structured_result"
            )
        action = self._host_bootstrap_action(requested_action)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                if state.pending_action_intent is None:
                    return self._replay_bound_host_adoption(
                        state=state,
                        expected_control_revision=expected_control_revision,
                        action=action,
                        action_key_sha256=action_key_sha256,
                        child_result_id=child_result_id,
                        stage_receipts=stage_receipts,
                    )
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                intent = state.pending_action_intent
                if (
                    intent.schema_version != "4.0.0"
                    or intent.action_type is not action
                    or intent.action_key_sha256 != action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Pending Host action does not match the adoption request"
                    )
                snapshot = self._project_state(state)
                if not snapshot["permissions"].get(
                    "control_adopt_host_model_result",
                    False,
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize Host result adoption"
                    )
                request, request_artifact = self._load_host_request(
                    state=state,
                    intent=intent,
                )
                self._verify_current_host_request_context(
                    state=state,
                    action=action,
                    request=request,
                )
                source_binding = build_host_model_action_source_binding(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                )
                child = self._load_host_child(
                    state=state,
                    action=action,
                    child_result_id=child_result_id,
                    expected_source_binding=source_binding,
                )
                if child_result_id in request["preexisting_result_ids"]:
                    raise ResearchTaskCoordinatorActionError(
                        "Host child existed before this prepared attempt"
                    )
                self._verify_host_stage_receipts(
                    request=request,
                    child=child,
                    stage_receipts=stage_receipts,
                )
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type=child["child_result_type"],
                    child_result_id=child["child_result_id"],
                    child_artifact=child["child_artifact"],
                    stage_receipts=stage_receipts,
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type=child["child_result_type"],
                    child_result_id=child["child_result_id"],
                    child_artifact=child["child_artifact"],
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            TaskDecompositionBundleStoreError,
            FocusedPlanCompilationStoreError,
            FocusedPlanError,
            CapabilityRegistryError,
            AnalysisWorkflowRegistryError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def cancel_pending_research_task_model_action(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        action_type: ControlAction | str,
        action_key_sha256: str,
        cancellation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Close one pending M5 model request without completing its scientific action."""

        try:
            action = ControlAction(action_type)
        except ValueError as error:
            raise ResearchTaskCoordinatorActionError(
                "Unsupported task-completion model action"
            ) from error
        required = {"researcher_id", "cancellation_reason", "confirmation"}
        confirmation = cancellation.get("confirmation")
        if (
            action not in M5_F2_MODEL_ACTIONS | M5_F4_MODEL_ACTIONS
            or set(cancellation) != required
            or not isinstance(confirmation, Mapping)
        ):
            raise ResearchTaskCoordinatorActionError(
                "Task-completion model cancellation has invalid fields"
            )
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                pending = state.pending_action_intent
                if pending is None:
                    existing = self._m5_cancellation_binding(
                        state=state,
                        action=action,
                        action_key_sha256=action_key_sha256,
                    )
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    stored = self._m5_model_cancellations.load(
                        task_id=task_id,
                        cancellation_id=str(existing.child_result_id),
                    )
                    expected_semantics = {
                        "researcher_id": str(cancellation["researcher_id"]),
                        "cancellation_reason": str(cancellation["cancellation_reason"]),
                        "confirmation": dict(confirmation),
                    }
                    if any(
                        stored.cancellation.get(field) != value
                        for field, value in expected_semantics.items()
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Cancellation replay differs from its immutable record"
                        )
                    return self._project_state(state)
                if (
                    state.control_revision != expected_control_revision
                    or pending.schema_version != "10.0.0"
                    or pending.action_type is not action
                    or pending.action_key_sha256 != action_key_sha256
                    or pending.model_action_request_artifact is None
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Pending M5 model request does not match this cancellation"
                    )
                snapshot = self._project_state(state)
                if not snapshot["permissions"].get(
                    M5_TASK_COMPLETION_CANCELLATION_PERMISSION,
                    False,
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize model-request cancellation"
                    )
                self._load_m5_model_request(state=state, intent=pending)
                bundle = self._m5_model_cancellations.persist(
                    task_id=task_id,
                    action_type=action,
                    source_action_intent_event_id=pending.event_id,
                    source_action_key_sha256=str(pending.action_key_sha256),
                    model_action_request_artifact=pending.model_action_request_artifact,
                    researcher_id=str(cancellation["researcher_id"]),
                    cancellation_reason=str(cancellation["cancellation_reason"]),
                    confirmation=dict(confirmation),
                    cancelled_at_utc=_runtime_timestamp(self._now),
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=pending.event_id,
                    child_result_type="task_completion_model_action_cancellation",
                    child_result_id=bundle.cancellation_id,
                    child_artifact=bundle.artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            TaskCompletionActionError,
            ResearchTaskControlStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _prepare_m5_semantic_dispatch_model_action(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        action = ControlAction.CLASSIFY_REQUEST
        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                if (
                    state.session.coordinator_contract_version
                    not in M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Semantic dispatch requires coordinator contract m5-0.2.0"
                    )
                pending = state.pending_action_intent
                if pending is not None:
                    if (
                        pending.schema_version != "11.0.0"
                        or pending.action_type is not action
                        or pending.model_executor_identity_sha256 != executor_identity
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "A different semantic dispatch request is already pending"
                        )
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    request, request_artifact = self._load_m5_model_request(
                        state=state,
                        intent=pending,
                    )
                    context = self._m5_semantic_dispatch_context(state)
                    if request["context_payload_sha256"] != _payload_sha256(context):
                        raise ResearchTaskCoordinatorActionError(
                            "Pending semantic dispatch request differs from current identity"
                        )
                    return self._m5_model_prepare_result(
                        state=state,
                        intent=pending,
                        request=request,
                        request_artifact=request_artifact,
                        context_packet=context,
                    )
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                snapshot = self._project_state(state)
                if snapshot.get("next_action") != action.value or not snapshot["permissions"].get(
                    "control_classify_request", False
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize semantic dispatch classification"
                    )
                context = self._m5_semantic_dispatch_context(state)
                payload_sha256 = _payload_sha256(context)
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=action,
                    payload_sha256=payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                identity = semantic_dispatcher_identity()
                request = build_semantic_dispatch_model_action_request(
                    task_id=state.session.task_id,
                    control_session_id=state.session.control_session_id,
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    semantic_dispatcher_identity_sha256=identity["identity_sha256"],
                    semantic_classification_contract_sha256=(
                        semantic_classification_contract_sha256()
                    ),
                    minimum_automatic_decomposition_confidence=(
                        SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
                    ),
                    model_executor_identity_sha256=executor_identity,
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=action,
                    payload_sha256=payload_sha256,
                    expected_action=action,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                    model_action_request_artifact=request_artifact,
                )
                return self._m5_model_prepare_result(
                    state=transaction.state(),
                    intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                    context_packet=context,
                )
        except (
            ModelActionHandoffError,
            SemanticDispatchBindingError,
            ResearchTaskControlStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _adopt_m5_semantic_dispatch_model_action_result(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        action_key_sha256: str,
        structured_result: Mapping[str, Any],
        stage_receipts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        result = dict(structured_result)
        structured_sha256 = _payload_sha256(result)
        stage_receipts_sha256 = _payload_sha256({"stage_receipts": list(stage_receipts)})
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                if state.pending_action_intent is None:
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    binding = self._bindings_by_action(state).get(ControlAction.CLASSIFY_REQUEST)
                    if binding is None or binding.model_action_receipt_artifact is None:
                        raise ResearchTaskCoordinatorActionError(
                            "No completed semantic dispatch adoption matches this replay"
                        )
                    bundle = self._load_semantic_dispatch_binding(state, binding)
                    receipt = self._control.verify_child_artifact(
                        task_id=task_id,
                        artifact=binding.model_action_receipt_artifact,
                    )
                    if (
                        receipt.get("action_key_sha256") != action_key_sha256
                        or receipt.get("adopted_structured_result_sha256") != structured_sha256
                        or bundle.classification.get("structured_result") != result
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Semantic dispatch replay differs from its immutable binding"
                        )
                    return self._project_state(state)
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                intent = state.pending_action_intent
                if (
                    intent.schema_version != "11.0.0"
                    or intent.action_type is not ControlAction.CLASSIFY_REQUEST
                    or intent.action_key_sha256 != action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Pending semantic dispatch action does not match adoption"
                    )
                snapshot = self._project_state(state)
                if not snapshot["permissions"].get(
                    "control_adopt_dispatch_classification",
                    False,
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize semantic dispatch adoption"
                    )
                request, request_artifact = self._load_m5_model_request(
                    state=state,
                    intent=intent,
                )
                context = self._m5_semantic_dispatch_context(state)
                if request["context_payload_sha256"] != _payload_sha256(context):
                    raise ResearchTaskCoordinatorActionError(
                        "Semantic dispatch adoption context drifted"
                    )
                try:
                    assessment = validate_semantic_classification_result(result)
                    validate_semantic_dispatch_model_stage_receipts(
                        request=request,
                        stage_receipts=stage_receipts,
                        structured_result_sha256=structured_sha256,
                    )
                except (
                    SemanticDispatchBindingError,
                    ModelActionHandoffError,
                ) as validation_error:
                    failure_code = (
                        "OUTPUT_CONTRACT_INVALID"
                        if isinstance(
                            validation_error,
                            SemanticDispatchBindingError,
                        )
                        else "HOST_RECEIPT_INVALID"
                    )
                    failure = self._semantic_dispatch.persist_failure(
                        task_id=task_id,
                        control_session_id=state.session.control_session_id,
                        control_session_request_sha256=state.session.request_sha256,
                        source_action_intent_event_id=intent.event_id,
                        source_action_key_sha256=str(intent.action_key_sha256),
                        model_action_request=request,
                        model_action_request_artifact=request_artifact,
                        model_executor_identity_sha256=str(intent.model_executor_identity_sha256),
                        structured_result_sha256=structured_sha256,
                        stage_receipts_sha256=stage_receipts_sha256,
                        failure_code=failure_code,
                        failure_reason=(
                            "Structured result failed the exact semantic classification contract."
                            if failure_code == "OUTPUT_CONTRACT_INVALID"
                            else "Host receipt failed the exact semantic classification binding."
                        ),
                    )
                    transaction.append_action_binding(
                        source_action_intent_event_id=intent.event_id,
                        child_result_type="semantic_dispatch_failure_terminal",
                        child_result_id=failure.failure_terminal_id,
                        child_artifact=failure.terminal_artifact,
                    )
                    return self._project_state(transaction.state())
                dispatch = self._dispatcher.dispatch_bound_assessment(
                    self._dispatch_request(state),
                    assessment,
                    minimum_automatic_decomposition_confidence=(
                        SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
                    ),
                )
                bundle = self._semantic_dispatch.persist(
                    task_id=task_id,
                    control_session_id=state.session.control_session_id,
                    control_session_request_sha256=state.session.request_sha256,
                    source_action_intent_event_id=intent.event_id,
                    source_action_key_sha256=str(intent.action_key_sha256),
                    model_action_request=request,
                    model_action_request_artifact=request_artifact,
                    model_executor_identity_sha256=str(intent.model_executor_identity_sha256),
                    structured_result=result,
                    dispatch_decision=dispatch,
                )
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type="semantic_dispatch_classification",
                    child_result_id=bundle.classification_id,
                    child_artifact=bundle.artifact_index_artifact,
                    stage_receipts=stage_receipts,
                    structured_result_sha256=structured_sha256,
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="semantic_dispatch_classification",
                    child_result_id=bundle.classification_id,
                    child_artifact=bundle.artifact_index_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            SemanticDispatchBindingError,
            ResearchTaskControlStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _m5_semantic_dispatch_context(self, state: ControlState) -> dict[str, Any]:
        if state.session.coordinator_contract_version not in M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS:
            raise ResearchTaskCoordinatorActionError(
                "Semantic dispatch context requires coordinator contract m5-0.2.0"
            )
        request = self._dispatch_request(state)
        fallback = self._dispatcher.dispatch(request)
        if fallback.status is not DispatchStatus.NEEDS_MODEL_CLASSIFICATION:
            raise ResearchTaskCoordinatorActionError(
                "Semantic dispatch context requires an abstaining fallback"
            )
        identity = semantic_dispatcher_identity()
        return {
            "schema_version": "0.1.0",
            "task_id": state.session.task_id,
            "control_session_id": state.session.control_session_id,
            "action_type": ControlAction.CLASSIFY_REQUEST.value,
            "raw_text": state.session.normalized_request,
            "normalized_text": state.session.normalized_request,
            "input_mode": state.session.input_mode,
            "conversation_context": state.session.conversation_context,
            "source_text_preservation": "IMMUTABLE_SESSION_CANONICAL_TEXT",
            "default_disease_context": "prostate cancer",
            "request_kind_vocabulary": [item.value for item in RequestKind],
            "output_contract": {
                "exact_fields": [
                    "request_kind",
                    "confidence",
                    "rationale",
                    "subject_types",
                    "suggested_playbook_families",
                ],
                "classification_contract_sha256": (semantic_classification_contract_sha256()),
                "minimum_automatic_decomposition_confidence": (
                    SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
                ),
                "automatic_decomposition_request_kinds": [
                    RequestKind.BROAD_RESEARCH.value,
                    RequestKind.ANALYSIS_TASK.value,
                ],
            },
            "dispatcher_identity": identity,
            "untrusted_input": True,
            "answer_scientific_question": False,
            "tools_allowed": False,
            "no_network": True,
            "live_model_access_authorized": False,
            "suggested_playbook_families_are_advisory": True,
        }

    def _prepare_m5_f2_model_action(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        action: ControlAction,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                pending = state.pending_action_intent
                if pending is not None:
                    if (
                        pending.schema_version != "10.0.0"
                        or pending.action_type is not action
                        or pending.model_executor_identity_sha256 != executor_identity
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "A different M5 model request is already pending"
                        )
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    request, request_artifact = self._load_m5_model_request(
                        state=state,
                        intent=pending,
                    )
                    context = self._m5_model_context(
                        state=state,
                        action=action,
                        executor_identity=executor_identity,
                    )
                    if (
                        request["context_payload_sha256"]
                        != _payload_sha256(context["context_packet"])
                        or request["task_completion_context_id"] != context["context_id"]
                        or request["task_completion_context_artifact"]
                        != context["context_artifact"]
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Pending M5 model request differs from the current exact context"
                        )
                    return self._m5_model_prepare_result(
                        state=state,
                        intent=pending,
                        request=request,
                        request_artifact=request_artifact,
                        context_packet=context["context_packet"],
                    )
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                snapshot = self._project_state(state)
                permission = M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]
                if snapshot.get("next_action") != action.value or not snapshot["permissions"].get(
                    permission, False
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize this M5 model action"
                    )
                context = self._m5_model_context(
                    state=state,
                    action=action,
                    executor_identity=executor_identity,
                )
                context_packet = context["context_packet"]
                payload_sha256 = _payload_sha256(context_packet)
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=action,
                    payload_sha256=payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                    task_completion_route=str(context["task_completion_route"]),
                    focused_plan_compilation_id=context.get("focused_plan_compilation_id"),
                    delivery_scope_authoring_packet_id=context.get(
                        "delivery_scope_authoring_packet_id"
                    ),
                    delivery_scope_contract_id=context.get("delivery_scope_contract_id"),
                    delivery_scope_approval_workflow_id=context.get(
                        "delivery_scope_approval_workflow_id"
                    ),
                    coverage_epoch_id=context.get("coverage_epoch_id"),
                    coverage_matrix_id=context.get("coverage_matrix_id"),
                    report_writing_packet_id=context.get("report_writing_packet_id"),
                    report_workflow_id=context.get("report_workflow_id"),
                    task_completion_replan_decision_id=context.get(
                        "task_completion_replan_decision_id"
                    ),
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                request = build_task_completion_model_action_request(
                    task_id=state.session.task_id,
                    control_session_id=state.session.control_session_id,
                    action_type=action,
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    context_id=str(context["context_id"]),
                    context_artifact=context["context_artifact"],
                    registry_identities=self._host_registry_identities(),
                    model_executor_identity_sha256=executor_identity,
                    independence_predecessor=context.get("independence_predecessor"),
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=action,
                    payload_sha256=payload_sha256,
                    expected_action=action,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                    model_action_request_artifact=request_artifact,
                    task_completion_route=str(context["task_completion_route"]),
                    focused_plan_compilation_id=context.get("focused_plan_compilation_id"),
                    delivery_scope_authoring_packet_id=context.get(
                        "delivery_scope_authoring_packet_id"
                    ),
                    delivery_scope_contract_id=context.get("delivery_scope_contract_id"),
                    delivery_scope_approval_workflow_id=context.get(
                        "delivery_scope_approval_workflow_id"
                    ),
                    coverage_epoch_id=context.get("coverage_epoch_id"),
                    coverage_matrix_id=context.get("coverage_matrix_id"),
                    report_writing_packet_id=context.get("report_writing_packet_id"),
                    report_workflow_id=context.get("report_workflow_id"),
                    task_completion_replan_decision_id=context.get(
                        "task_completion_replan_decision_id"
                    ),
                )
                return self._m5_model_prepare_result(
                    state=transaction.state(),
                    intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                    context_packet=context_packet,
                )
        except (
            ModelActionHandoffError,
            TaskCompletionActionError,
            DeliveryScopeApprovalError,
            ResearchTaskReportWorkflowError,
            ResearchTaskReportWritingInputError,
            ResearchTaskControlStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _adopt_m5_f2_model_action_result(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        action: ControlAction,
        action_key_sha256: str,
        structured_result: Mapping[str, Any],
        stage_receipts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        result = dict(structured_result)
        structured_sha256 = _payload_sha256(result)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                if state.pending_action_intent is None:
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    binding = self._bindings_by_action(state).get(action)
                    if binding is None or binding.model_action_receipt_artifact is None:
                        raise ResearchTaskCoordinatorActionError(
                            "No completed M5 model adoption matches this replay"
                        )
                    receipt_payload = self._control.verify_child_artifact(
                        task_id=task_id,
                        artifact=binding.model_action_receipt_artifact,
                    )
                    if (
                        receipt_payload.get("action_key_sha256") != action_key_sha256
                        or receipt_payload.get("adopted_structured_result_sha256")
                        != structured_sha256
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "M5 model adoption replay differs from its immutable receipt"
                        )
                    return self._project_state(state)
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                intent = state.pending_action_intent
                if (
                    intent.schema_version != "10.0.0"
                    or intent.action_type is not action
                    or intent.action_key_sha256 != action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Pending M5 model action does not match the adoption request"
                    )
                snapshot = self._project_state(state)
                adoption_permission = {
                    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: (
                        "control_adopt_evidence_delivery_scope_proposal"
                    ),
                    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: (
                        "control_adopt_focused_delivery_scope_proposal"
                    ),
                    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: (
                        "control_adopt_delivery_scope_review"
                    ),
                    ControlAction.SUBMIT_REPORT_PROPOSAL: ("control_adopt_report_proposal"),
                    ControlAction.FINALIZE_REPORT_REVIEW: ("control_adopt_report_review"),
                }[action]
                if not snapshot["permissions"].get(adoption_permission, False):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize this M5 model adoption"
                    )
                request, request_artifact = self._load_m5_model_request(
                    state=state,
                    intent=intent,
                )
                context = self._m5_model_context(
                    state=state,
                    action=action,
                    executor_identity=str(intent.model_executor_identity_sha256),
                )
                if request["context_payload_sha256"] != _payload_sha256(context["context_packet"]):
                    raise ResearchTaskCoordinatorActionError(
                        "M5 adoption context drifted after request preparation"
                    )
                identity_field = {
                    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: "proposed_by",
                    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: "proposed_by",
                    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: "reviewer_id",
                    ControlAction.SUBMIT_REPORT_PROPOSAL: None,
                    ControlAction.FINALIZE_REPORT_REVIEW: "reviewer_id",
                }[action]
                if (
                    identity_field is not None
                    and result.get(identity_field) != intent.model_executor_identity_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        f"M5 structured result {identity_field} differs from its executor"
                    )
                validate_task_completion_model_stage_receipts(
                    request=request,
                    stage_receipts=stage_receipts,
                    structured_result_sha256=structured_sha256,
                )
                if action is ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL:
                    from pca_research_agent.coordinator.evidence_scope import (
                        EvidenceScopeControlBridge,
                    )

                    contract = EvidenceScopeControlBridge(self).compile(
                        state, executor_identity=str(intent.model_executor_identity_sha256),
                        proposal=result,
                    )
                    bundle = self._delivery_scope_contracts.persist(contract=contract)
                    child_result_type = "delivery_scope_contract"
                    child_result_id = bundle.delivery_scope_contract_id
                    child_artifact = bundle.artifact_index_artifact
                elif action is ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL:
                    contract = self._m5_focused_scope.compile_contract(
                        task_id=task_id,
                        packet_id=str(intent.delivery_scope_authoring_packet_id),
                        authoring=result,
                        created_at_utc=intent.occurred_at_utc,
                    )
                    bundle = self._delivery_scope_contracts.persist(contract=contract)
                    child_result_type = "delivery_scope_contract"
                    child_result_id = bundle.delivery_scope_contract_id
                    child_artifact = bundle.artifact_index_artifact
                elif action is ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW:
                    workflow_id = str(intent.delivery_scope_approval_workflow_id)
                    self._delivery_scope_approval.finalize_review(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        scientific_review=result,
                    )
                    child_artifact = self._delivery_scope_approval_store.reference(
                        self._delivery_scope_approval_store.stage_path(
                            task_id=task_id,
                            workflow_id=workflow_id,
                            artifact_type=("research_task_delivery_scope_independent_review"),
                        ),
                        artifact_type=("research_task_delivery_scope_independent_review"),
                    )
                    child_result_type = "delivery_scope_independent_review"
                    child_result_id = "delivery_scope_review_" + str(child_artifact["sha256"])[:16]
                elif action is ControlAction.SUBMIT_REPORT_PROPOSAL:
                    proposal = _bind_report_id(result)
                    report_workflow = ResearchTaskReportWorkflow(
                        self._runs_root,
                        capability_registry=self._capability_registry,
                        workflow_registry=self._workflow_registry,
                        now=lambda: datetime.fromisoformat(intent.occurred_at_utc),
                    )
                    submitted = report_workflow.submit_proposal(
                        task_id=task_id,
                        report_writing_packet_id=str(intent.report_writing_packet_id),
                        proposer_id=str(intent.model_executor_identity_sha256),
                        report=proposal,
                    )
                    workflow_id = str(submitted["workflow_id"])
                    child_artifact = self._report_workflow_store.reference(
                        self._report_workflow_store.stage_path(
                            task_id=task_id,
                            workflow_id=workflow_id,
                            artifact_type="research_task_report_proposal",
                        ),
                        artifact_type="research_task_report_proposal",
                    )
                    child_result_type = "research_task_report_proposal"
                    child_result_id = workflow_id
                else:
                    workflow_id = str(intent.report_workflow_id)
                    report_workflow = ResearchTaskReportWorkflow(
                        self._runs_root,
                        capability_registry=self._capability_registry,
                        workflow_registry=self._workflow_registry,
                        now=lambda: datetime.fromisoformat(intent.occurred_at_utc),
                    )
                    report_workflow.finalize_review(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        scientific_review=result,
                    )
                    child_artifact = self._report_workflow_store.reference(
                        self._report_workflow_store.stage_path(
                            task_id=task_id,
                            workflow_id=workflow_id,
                            artifact_type="research_task_report_independent_review",
                        ),
                        artifact_type="research_task_report_independent_review",
                    )
                    child_result_type = "research_task_report_independent_review"
                    child_result_id = (
                        "research_task_report_review_" + str(child_artifact["sha256"])[:16]
                    )
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type=child_result_type,
                    child_result_id=child_result_id,
                    child_artifact=child_artifact,
                    stage_receipts=stage_receipts,
                    independence_predecessor=request.get(
                        "task_completion_independence_predecessor"
                    ),
                    structured_result_sha256=structured_sha256,
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type=child_result_type,
                    child_result_id=child_result_id,
                    child_artifact=child_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            TaskCompletionActionError,
            DeliveryScopeApprovalError,
            DeliveryScopeContractStoreError,
            ResearchTaskReportSemanticError,
            ResearchTaskReportWorkflowError,
            ResearchTaskReportWritingInputError,
            ResearchTaskControlStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _m5_model_context(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        executor_identity: str,
    ) -> dict[str, Any]:
        if action in M5_F2_MODEL_ACTIONS:
            return self._m5_f2_model_context(
                state=state,
                action=action,
                executor_identity=executor_identity,
            )
        if action in M5_F4_MODEL_ACTIONS:
            return self._m5_f4_model_context(
                state=state,
                action=action,
                executor_identity=executor_identity,
            )
        raise ResearchTaskCoordinatorActionError("M5 model context action is unsupported")

    def _m5_f2_model_context(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        executor_identity: str,
    ) -> dict[str, Any]:
        bindings = self._m5_active_bindings(state)
        if action is ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL:
            from pca_research_agent.coordinator.evidence_scope import EvidenceScopeControlBridge

            context = EvidenceScopeControlBridge(self).context(
                state, executor_identity=executor_identity,
            )
            context.pop("source_state")
            return context
        if action is ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL:
            packet_binding = bindings.get(ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING)
            if (
                packet_binding is None
                or packet_binding.child_result_id is None
                or packet_binding.child_artifact is None
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Focused delivery-scope proposal lacks its authoring packet"
                )
            packet, prepared = self._m5_focused_scope.load_authoring_context(
                task_id=state.session.task_id,
                packet_id=str(packet_binding.child_result_id),
            )
            if packet.artifact != packet_binding.child_artifact:
                raise ResearchTaskCoordinatorActionError(
                    "Bound authoring packet differs from its authoritative Store"
                )
            return {
                "context_id": packet.packet_id,
                "context_artifact": packet.artifact,
                "context_packet": {
                    **dict(prepared["model_request"]),
                    "required_proposer_id": executor_identity,
                    "live_model_access_authorized": False,
                    "no_network": True,
                },
                "task_completion_route": packet.packet["task_completion_route"],
                "focused_plan_compilation_id": packet.packet["focused_plan_compilation_id"],
                "delivery_scope_authoring_packet_id": packet.packet_id,
                "delivery_scope_contract_id": packet.packet["parent_delivery_scope_contract_id"],
                "task_completion_replan_decision_id": packet.packet["source_replan_decision_id"],
                "independence_predecessor": None,
            }
        if action is not ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW:
            raise ResearchTaskCoordinatorActionError("M5 model context action is unsupported")
        contract_binding = (
            bindings.get(ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL)
            or bindings.get(ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL)
        )
        packet_binding = bindings.get(ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW)
        if (
            contract_binding is None
            or contract_binding.child_result_id is None
            or contract_binding.model_action_receipt_artifact is None
            or packet_binding is None
            or packet_binding.child_result_id is None
            or packet_binding.child_artifact is None
        ):
            raise ResearchTaskCoordinatorActionError(
                "Delivery-scope review lacks its proposal receipt or review packet"
            )
        proposal_receipt = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=contract_binding.model_action_receipt_artifact,
        )
        stages = proposal_receipt.get("stage_receipts")
        if not isinstance(stages, list) or len(stages) != 1:
            raise ResearchTaskCoordinatorActionError(
                "Delivery-scope proposal receipt lacks one Host stage"
            )
        proposer_stage = stages[0]
        predecessor = {
            field: proposer_stage[field]
            for field in (
                "model_provider_label",
                "model_name_label",
                "host_client_label",
                "host_session_label_sha256",
            )
        }
        packet_payload = self._delivery_scope_approval_store.load_stage(
            task_id=state.session.task_id,
            workflow_id=str(packet_binding.child_result_id),
            artifact_type="research_task_delivery_scope_approval_packet",
        )
        if (
            packet_payload.get("proposer_id")
            != proposal_receipt.get("model_executor_identity_sha256")
            or packet_payload.get("delivery_scope_contract_id") != contract_binding.child_result_id
        ):
            raise ResearchTaskCoordinatorActionError(
                "Review packet proposer does not match the adopted proposal executor"
            )
        replan_context = self._m5_active_replan_context(state)
        return {
            "context_id": str(packet_binding.child_result_id),
            "context_artifact": dict(packet_binding.child_artifact),
            "context_packet": {
                "approval_packet": packet_payload,
                "required_reviewer_id": executor_identity,
                "review_contract": {
                    "actions": ["APPROVE", "REVISE", "BLOCK"],
                    "required_dimensions": [
                        "RESEARCH_SCOPE_COVERAGE",
                        "DELIVERY_ITEM_COMPLETENESS",
                        "ACCEPTANCE_CRITERIA_TESTABILITY",
                        "ROOT_PLAN_ALIGNMENT",
                        "TIMING_AND_CHANGE_DISCLOSURE",
                        "SAFETY_AND_PERMISSION_BOUNDARIES",
                    ],
                    "reviewer_must_differ_from_proposer": True,
                },
                "live_model_access_authorized": False,
                "no_network": True,
            },
            "task_completion_route": ("REPLAN" if replan_context is not None else "NORMAL"),
            "delivery_scope_contract_id": str(contract_binding.child_result_id),
            "delivery_scope_approval_workflow_id": str(packet_binding.child_result_id),
            "task_completion_replan_decision_id": (
                str(replan_context["decision_id"]) if replan_context is not None else None
            ),
            "independence_predecessor": predecessor,
        }

    def _m5_f4_model_context(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        executor_identity: str,
    ) -> dict[str, Any]:
        bindings = self._m5_active_report_bindings(state)
        capture_binding = bindings.get(ControlAction.CAPTURE_REPORT_WRITING_INPUTS)
        if (
            capture_binding is None
            or capture_binding.child_result_id is None
            or capture_binding.child_artifact is None
        ):
            raise ResearchTaskCoordinatorActionError(
                "Report model action lacks one bound writing-input packet"
            )
        packet = self._report_inputs.verify_current(
            task_id=state.session.task_id,
            report_writing_packet_id=str(capture_binding.child_result_id),
        )
        if packet.artifact_index_artifact != capture_binding.child_artifact:
            raise ResearchTaskCoordinatorActionError(
                "Bound report-writing packet differs from its authoritative Store"
            )
        identity = {
            "task_completion_route": "NORMAL",
            "delivery_scope_contract_id": str(packet.packet["delivery_scope_contract_id"]),
            "coverage_epoch_id": str(packet.packet["coverage_epoch_id"]),
            "coverage_matrix_id": str(packet.packet["coverage_matrix_id"]),
            "report_writing_packet_id": packet.report_writing_packet_id,
        }
        if action is ControlAction.SUBMIT_REPORT_PROPOSAL:
            return {
                "context_id": packet.report_writing_packet_id,
                "context_artifact": packet.artifact_index_artifact,
                "context_packet": {
                    "writing_packet": packet.packet,
                    "required_proposer_id": executor_identity,
                    "report_schema_id": (
                        "https://prostate-cancer-research-agent.local/schemas/"
                        "research_task_report.schema.json"
                    ),
                    "live_model_access_authorized": False,
                    "no_network": True,
                },
                **identity,
                "report_workflow_id": None,
                "independence_predecessor": None,
            }
        if action is not ControlAction.FINALIZE_REPORT_REVIEW:
            raise ResearchTaskCoordinatorActionError("M5 F4 model context action is unsupported")
        proposal_binding = bindings.get(ControlAction.SUBMIT_REPORT_PROPOSAL)
        if (
            proposal_binding is None
            or proposal_binding.child_result_id is None
            or proposal_binding.child_artifact is None
            or proposal_binding.model_action_receipt_artifact is None
        ):
            raise ResearchTaskCoordinatorActionError(
                "Report review lacks its adopted proposal and Host receipt"
            )
        workflow_id = str(proposal_binding.child_result_id)
        proposal = self._report_workflow_store.load_stage(
            task_id=state.session.task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_proposal",
        )
        semantic_check = self._report_workflow_store.load_stage(
            task_id=state.session.task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_proposal_semantic_check",
        )
        workflow_packet = self._report_workflow_store.load_stage(
            task_id=state.session.task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_workflow_packet",
        )
        authoritative_proposal = self._report_workflow_store.reference(
            self._report_workflow_store.stage_path(
                task_id=state.session.task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_report_proposal",
            ),
            artifact_type="research_task_report_proposal",
        )
        proposal_receipt = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=proposal_binding.model_action_receipt_artifact,
        )
        stages = proposal_receipt.get("stage_receipts")
        if (
            authoritative_proposal != proposal_binding.child_artifact
            or not isinstance(stages, list)
            or len(stages) != 1
            or workflow_packet.get("proposer_id")
            != proposal_receipt.get("model_executor_identity_sha256")
            or workflow_packet.get("source_report_writing_packet_id")
            != packet.report_writing_packet_id
        ):
            raise ResearchTaskCoordinatorActionError(
                "Report review predecessor differs from the adopted proposal executor"
            )
        predecessor = {
            field: stages[0][field]
            for field in (
                "model_provider_label",
                "model_name_label",
                "host_client_label",
                "host_session_label_sha256",
            )
        }
        return {
            "context_id": workflow_id,
            "context_artifact": authoritative_proposal,
            "context_packet": {
                "writing_packet": packet.packet,
                "report_proposal": proposal,
                "proposal_semantic_check": semantic_check,
                "required_reviewer_id": executor_identity,
                "review_contract": {
                    "actions": ["APPROVE", "REVISE", "BLOCK"],
                    "required_dimensions": [
                        "SCOPE_AND_SOURCE_FIDELITY",
                        "CLAIM_STRENGTH_AND_INFERENCE_BOUNDARY",
                        "NUMERIC_AND_CITATION_TRACE",
                        "METHOD_QC_LIMITATIONS_COMPLETENESS",
                        "ABSTRACT_DISCUSSION_CONCLUSION_FIDELITY",
                        "NO_CAUSAL_CLINICAL_OR_COMPLETION_OVERREACH",
                    ],
                    "reviewer_must_differ_from_proposer": True,
                },
                "live_model_access_authorized": False,
                "no_network": True,
            },
            **identity,
            "report_workflow_id": workflow_id,
            "independence_predecessor": predecessor,
        }

    def _load_m5_model_request(
        self,
        *,
        state: ControlState,
        intent: ControlEvent,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        artifact = intent.model_action_request_artifact
        if artifact is None:
            raise ResearchTaskCoordinatorActionError(
                "Pending M5 model intent omitted its request Artifact"
            )
        payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=artifact,
        )
        request, stored_artifact = self._model_actions.load_request(
            task_id=state.session.task_id,
            model_action_request_id=str(payload["model_action_request_id"]),
        )
        if stored_artifact != artifact or request != payload:
            raise ResearchTaskCoordinatorActionError(
                "M5 model request differs from its immutable Store"
            )
        verify_model_action_request_binding(
            request=request,
            request_artifact=stored_artifact,
            source_action_intent=intent,
        )
        return request, stored_artifact

    def _load_semantic_dispatch_binding(
        self,
        state: ControlState,
        binding: ControlEvent,
    ) -> Any:
        if (
            binding.child_result_type != "semantic_dispatch_classification"
            or binding.child_result_id is None
            or binding.child_artifact is None
            or binding.model_action_receipt_artifact is None
        ):
            raise SemanticDispatchBindingError("Semantic dispatch control binding is incomplete")
        source_intent = self._source_intent(state, binding)
        if (
            source_intent.schema_version != "11.0.0"
            or source_intent.action_type is not ControlAction.CLASSIFY_REQUEST
        ):
            raise SemanticDispatchBindingError(
                "Semantic dispatch binding lacks its v11 source intent"
            )
        bundle = self._semantic_dispatch.load(
            task_id=state.session.task_id,
            classification_id=str(binding.child_result_id),
        )
        expected_dispatch = self._dispatcher.dispatch_bound_assessment(
            self._dispatch_request(state),
            bundle.assessment,
            minimum_automatic_decomposition_confidence=(SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR),
        )
        if bundle.classification.get("dispatch_decision") != expected_dispatch.to_dict():
            raise SemanticDispatchBindingError(
                "Semantic dispatch classification no longer produces its bound route"
            )
        if bundle.artifact_index_artifact != binding.child_artifact:
            raise SemanticDispatchBindingError(
                "Semantic dispatch binding differs from its Artifact Index"
            )
        request, request_artifact = self._load_m5_model_request(
            state=state,
            intent=source_intent,
        )
        classification = bundle.classification
        if (
            classification["control_session_id"] != state.session.control_session_id
            or classification["control_session_request_sha256"] != state.session.request_sha256
            or classification["source_action_intent_event_id"] != source_intent.event_id
            or classification["source_action_key_sha256"] != source_intent.action_key_sha256
            or classification["model_action_request_id"] != request["model_action_request_id"]
            or classification["model_action_request_artifact"] != request_artifact
        ):
            raise SemanticDispatchBindingError(
                "Semantic dispatch classification differs from its source authority"
            )
        receipt_payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=binding.model_action_receipt_artifact,
        )
        receipt, receipt_artifact = self._model_actions.load_receipt(
            task_id=state.session.task_id,
            model_action_receipt_id=str(receipt_payload["model_action_receipt_id"]),
        )
        expected_receipt = build_model_action_receipt(
            request=request,
            request_artifact=request_artifact,
            source_action_intent=source_intent,
            child_result_type="semantic_dispatch_classification",
            child_result_id=bundle.classification_id,
            child_artifact=bundle.artifact_index_artifact,
            stage_receipts=receipt["stage_receipts"],
            structured_result_sha256=classification["structured_result_sha256"],
        )
        if (
            receipt != receipt_payload
            or receipt != expected_receipt
            or receipt_artifact != binding.model_action_receipt_artifact
        ):
            raise SemanticDispatchBindingError(
                "Semantic dispatch receipt differs from its immutable binding"
            )
        return bundle

    def _load_semantic_dispatch_failure(
        self,
        state: ControlState,
        binding: ControlEvent,
    ) -> Any:
        if (
            binding.child_result_type != "semantic_dispatch_failure_terminal"
            or binding.child_result_id is None
            or binding.child_artifact is None
            or binding.model_action_receipt_artifact is not None
        ):
            raise SemanticDispatchBindingError(
                "Semantic dispatch failure control binding is incomplete"
            )
        source_intent = self._source_intent(state, binding)
        if (
            source_intent.schema_version != "11.0.0"
            or source_intent.action_type is not ControlAction.CLASSIFY_REQUEST
        ):
            raise SemanticDispatchBindingError(
                "Semantic dispatch failure lacks its v11 source intent"
            )
        failure = self._semantic_dispatch.load_failure(
            task_id=state.session.task_id,
            failure_terminal_id=str(binding.child_result_id),
        )
        terminal = failure.terminal
        if (
            failure.terminal_artifact != binding.child_artifact
            or terminal.get("control_session_id") != state.session.control_session_id
            or terminal.get("control_session_request_sha256") != state.session.request_sha256
            or terminal.get("source_action_intent_event_id") != source_intent.event_id
            or terminal.get("source_action_key_sha256") != source_intent.action_key_sha256
            or terminal.get("model_action_request_artifact")
            != source_intent.model_action_request_artifact
            or terminal.get("model_executor_identity_sha256")
            != source_intent.model_executor_identity_sha256
            or terminal.get("retry_authorized") is not False
        ):
            raise SemanticDispatchBindingError(
                "Semantic dispatch failure differs from its source authority"
            )
        return failure

    @staticmethod
    def _m5_cancellation_binding(
        *,
        state: ControlState,
        action: ControlAction,
        action_key_sha256: str,
    ) -> ControlEvent:
        intents = {
            event.event_id: event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_INTENT
        }
        matches: list[ControlEvent] = []
        for event in state.events:
            if (
                event.event_kind is not ControlEventKind.ACTION_BINDING
                or event.child_result_type != "task_completion_model_action_cancellation"
            ):
                continue
            intent = intents.get(str(event.source_action_intent_event_id))
            if (
                intent is not None
                and intent.action_type is action
                and intent.action_key_sha256 == action_key_sha256
            ):
                matches.append(event)
        if len(matches) != 1:
            raise ResearchTaskCoordinatorActionError(
                "No unique completed model-request cancellation matches this replay"
            )
        return matches[0]

    @staticmethod
    def _m5_model_prepare_result(
        *,
        state: ControlState,
        intent: ControlEvent,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
        context_packet: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "schema_version": request["schema_version"],
            "status": "MODEL_ACTION_REQUEST_PREPARED",
            "task_id": state.session.task_id,
            "control_revision": state.control_revision,
            "action_type": intent.action_type.value,
            "action_key_sha256": intent.action_key_sha256,
            "child_attempt_label": intent.child_attempt_label,
            "model_action_request": dict(request),
            "model_action_request_artifact": dict(request_artifact),
            "context_packet": dict(context_packet),
            "expected_stage_names": list(request["expected_stage_names"]),
            "live_model_access_authorized": False,
            "instructions": (
                "Run no model unless a separate task-specific access packet authorizes "
                "the exact request. Return one structured result and complete Host receipt."
            ),
        }

    def prepare_research_task_evidence_entry(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one v5 Host request without authorizing network execution."""

        action = ControlAction.AUTHOR_EVIDENCE_ENTRY
        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                pending = state.pending_action_intent
                if pending is not None and pending.schema_version == "5.0.0":
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    return self._recover_host_prepare(
                        state=state,
                        action=action,
                        executor_identity=executor_identity,
                    )
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                if pending is not None:
                    raise ResearchTaskCoordinatorActionError(
                        "A different action intent is already pending"
                    )
                snapshot = self._project_state(state)
                if snapshot.get("next_action") != action.value or not snapshot["permissions"].get(
                    "control_prepare_evidence_entry",
                    False,
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize Evidence-entry authoring"
                    )
                action_context = self._action_context(
                    state,
                    action=action,
                    decision_payload=None,
                )
                context_packet = self._host_context_packet(
                    state=state,
                    action=action,
                    action_context=action_context,
                )
                payload_sha256 = _payload_sha256(context_packet)
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=action,
                    payload_sha256=payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                decomposition = action_context["decomposition"]
                request = build_model_action_request(
                    task_id=state.session.task_id,
                    control_session_id=state.session.control_session_id,
                    action_type=action,
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    action_predecessor_artifact=(decomposition.artifact_index_artifact),
                    registry_identities=self._host_registry_identities(action),
                    preexisting_result_ids=self._preexisting_host_result_ids(
                        task_id=state.session.task_id,
                        action=action,
                    ),
                    model_executor_identity_sha256=executor_identity,
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=action,
                    payload_sha256=payload_sha256,
                    expected_action=action,
                    execution_mode="CODEX_HOST_HANDOFF",
                    model_executor_identity_sha256=executor_identity,
                    model_action_request_artifact=request_artifact,
                )
                return self._host_prepare_result(
                    state=transaction.state(),
                    intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                    context_packet=context_packet,
                )
        except (
            ModelActionHandoffError,
            TaskDecompositionBundleStoreError,
            CapabilityRegistryError,
            AnalysisWorkflowRegistryError,
            EvidenceEntryEligibilityError,
            EvidenceEntryBundleStoreError,
            EvidenceRuntimeRegistryError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def adopt_research_task_evidence_entry(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        evidence_entry_bundle_id: str,
        stage_receipts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Adopt one exact M4f bundle and stop for a future researcher decision."""

        action = ControlAction.AUTHOR_EVIDENCE_ENTRY
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                if state.pending_action_intent is None:
                    return self._replay_bound_host_adoption(
                        state=state,
                        expected_control_revision=expected_control_revision,
                        action=action,
                        action_key_sha256=expected_action_key_sha256,
                        child_result_id=evidence_entry_bundle_id,
                        stage_receipts=stage_receipts,
                    )
                if state.control_revision != expected_control_revision:
                    raise ResearchTaskCoordinatorActionError("Control revision is stale")
                intent = state.pending_action_intent
                if (
                    intent.schema_version != "5.0.0"
                    or intent.action_type is not action
                    or intent.action_key_sha256 != expected_action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Pending Evidence-entry action does not match adoption"
                    )
                snapshot = self._project_state(state)
                if not snapshot["permissions"].get(
                    "control_adopt_evidence_entry",
                    False,
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Current state does not authorize Evidence-entry adoption"
                    )
                request, request_artifact = self._load_host_request(
                    state=state,
                    intent=intent,
                )
                self._verify_current_host_request_context(
                    state=state,
                    action=action,
                    request=request,
                )
                source_binding = build_host_model_action_source_binding(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                )
                child = self._load_host_child(
                    state=state,
                    action=action,
                    child_result_id=evidence_entry_bundle_id,
                    expected_source_binding=source_binding,
                )
                if evidence_entry_bundle_id in request["preexisting_result_ids"]:
                    raise ResearchTaskCoordinatorActionError(
                        "Evidence-entry child existed before this prepared attempt"
                    )
                self._verify_host_stage_receipts(
                    request=request,
                    child=child,
                    stage_receipts=stage_receipts,
                )
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type=child["child_result_type"],
                    child_result_id=child["child_result_id"],
                    child_artifact=child["child_artifact"],
                    stage_receipts=stage_receipts,
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type=child["child_result_type"],
                    child_result_id=child["child_result_id"],
                    child_artifact=child["child_artifact"],
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            TaskDecompositionBundleStoreError,
            CapabilityRegistryError,
            AnalysisWorkflowRegistryError,
            EvidenceEntryCandidateError,
            EvidenceEntryEligibilityError,
            EvidenceEntryReviewError,
            EvidenceEntryBundleStoreError,
            EvidenceRuntimeRegistryError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def decide_research_task_evidence_network(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        evidence_entry_bundle_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record one final decision for the exact frozen Evidence-entry bundle."""

        required = {"action", "researcher_id", "decision_reason", "confirmations"}
        if set(researcher_decision) != required:
            raise ResearchTaskCoordinatorActionError(
                "Evidence network researcher decision has invalid fields"
            )
        confirmations = researcher_decision["confirmations"]
        if not isinstance(confirmations, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "Evidence network confirmations must be an object"
            )
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                entry_binding = bindings.get(ControlAction.AUTHOR_EVIDENCE_ENTRY)
                if entry_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Evidence network decision requires a bound Evidence entry"
                    )
                entry = self._load_evidence_entry(state, entry_binding)
                if entry.evidence_entry_bundle_id != evidence_entry_bundle_id:
                    raise ResearchTaskCoordinatorActionError(
                        "Researcher decision names a different Evidence entry"
                    )
                preview = build_evidence_network_researcher_decision(
                    entry=entry,
                    action=str(researcher_decision["action"]),
                    researcher_id=str(researcher_decision["researcher_id"]),
                    decision_reason=str(researcher_decision["decision_reason"]),
                    confirmations={str(key): value for key, value in confirmations.items()},
                    decided_at_utc="2000-01-01T00:00:00+00:00",
                )
                payload = preview.to_dict()
                for key in (
                    "schema_version",
                    "decision_id",
                    "decision_sha256",
                    "decided_at_utc",
                ):
                    payload.pop(key)
                payload_sha256 = _payload_sha256(payload)
                existing_binding = bindings.get(ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_evidence_network_researcher_decision(
                        entry=entry,
                        action=preview.action,
                        researcher_id=preview.researcher_id,
                        decision_reason=preview.decision_reason,
                        confirmations=preview.confirmations,
                        decided_at_utc=intent.occurred_at_utc,
                    )
                    existing = self._evidence_network_decisions.load(
                        task_id=task_id,
                        evidence_entry_bundle_id=evidence_entry_bundle_id,
                    )
                    if (
                        existing.decision != expected
                        or existing_binding.child_result_id != expected.decision_id
                        or existing_binding.child_artifact != existing.decision_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing network decision differs from this replay"
                        )
                    if expected.action.value == "APPROVE":
                        self._ensure_evidence_network_release(
                            state=state,
                            entry=entry,
                            decision_bundle=existing,
                            decision_binding=existing_binding,
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is None:
                    if state.control_revision != expected_control_revision:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                elif (
                    pending.schema_version != "6.0.0"
                    or pending.action_type is not ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS
                    or expected_control_revision
                    not in {state.control_revision, state.control_revision - 1}
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is pending"
                    )
                intent = transaction.append_action_intent(
                    action_type=ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
                    payload_sha256=payload_sha256,
                    expected_action=ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
                    execution_mode="EVIDENCE_NETWORK",
                    evidence_entry_bundle_id=evidence_entry_bundle_id,
                )
                decision = build_evidence_network_researcher_decision(
                    entry=entry,
                    action=preview.action,
                    researcher_id=preview.researcher_id,
                    decision_reason=preview.decision_reason,
                    confirmations=preview.confirmations,
                    decided_at_utc=intent.occurred_at_utc,
                )
                decision_bundle = self._evidence_network_decisions.persist(
                    entry=entry,
                    decision=decision,
                )
                binding = transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="evidence_network_researcher_decision",
                    child_result_id=decision.decision_id,
                    child_artifact=decision_bundle.decision_artifact,
                )
                state = transaction.state()
                if decision.action.value == "APPROVE":
                    self._ensure_evidence_network_release(
                        state=state,
                        entry=entry,
                        decision_bundle=decision_bundle,
                        decision_binding=binding,
                    )
                return self._project_state(state)
        except (
            EvidenceEntryBundleStoreError,
            EvidenceNetworkDecisionError,
            EvidenceNetworkReleaseError,
            ResearchTaskControlStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def execute_research_task_evidence_search_citation(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        expected_execution_release_sha256: str,
    ) -> dict[str, Any]:
        """Execute or adopt one exact approved Search-to-Citation attempt."""

        return self._advance_evidence_network_attempt(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            expected_action_key_sha256=None,
            expected_execution_release_sha256=(expected_execution_release_sha256),
            recovery_decision=None,
            initial_execution=True,
        )

    def resume_research_task_evidence_network_attempt(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        recovery_decision: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resume exact pending work; repeat an unknown request only when authorized."""

        return self._advance_evidence_network_attempt(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            expected_action_key_sha256=expected_action_key_sha256,
            expected_execution_release_sha256=None,
            recovery_decision=recovery_decision,
            initial_execution=False,
        )

    def prepare_research_task_relevance_entry(
        self,
        *,
        task_id: str,
    ) -> dict[str, Any]:
        """Freeze one verified abstract snapshot and bind its M4i entry."""

        try:
            with self._control.read_state(task_id) as initial_state:
                if ControlAction.PREPARE_RELEVANCE_ENTRY in self._bindings_by_action(initial_state):
                    return self._project_state(initial_state)
            source = verify_relevance_entry_source(
                runs_root=self._runs_root,
                task_id=task_id,
                allow_pending_prepare=True,
            )
            source_state = source.control_state
            terminal = source.network_attempt.terminal
            provenance = source.search_manifest.execution_provenance
            if terminal is None or provenance is None:
                raise ResearchTaskCoordinatorActionError(
                    "Verified Relevance source lost its terminal provenance"
                )
            action_payload = {
                "schema_version": "0.1.0",
                "task_id": task_id,
                "control_session_id": source_state.session.control_session_id,
                "source_control_revision": source_state.control_revision,
                "control_head_event_id": source_state.events[-1].event_id,
                "control_head_event_sha256": source.control_head_event_sha256,
                "evidence_entry_bundle_id": (source.evidence_entry.evidence_entry_bundle_id),
                "network_decision_id": source.network_decision.decision.decision_id,
                "network_release_id": source.network_release.release.release_id,
                "network_attempt_id": source.network_attempt.context.attempt_id,
                "network_terminal_id": terminal.terminal_id,
                "research_question_graph_id": provenance.research_question_graph_id,
                "research_question_node_id": provenance.research_question_node_id,
                "research_question_node_sha256": (provenance.research_question_node_sha256),
                "research_question_sha256": hashlib.sha256(
                    source.research_question.encode("utf-8")
                ).hexdigest(),
                "source_artifacts": source.source_artifacts(),
            }
            payload_sha256 = _payload_sha256(action_payload)
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                if ControlAction.PREPARE_RELEVANCE_ENTRY in self._bindings_by_action(state):
                    return self._project_state(state)
                pending = state.pending_action_intent
                observed_source_events = state.events[:-1] if pending is not None else state.events
                if observed_source_events != source_state.events:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance source control head changed before entry preparation"
                    )
                if pending is not None and (
                    pending.schema_version != "7.0.0"
                    or pending.action_type is not ControlAction.PREPARE_RELEVANCE_ENTRY
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                intent = transaction.append_action_intent(
                    action_type=ControlAction.PREPARE_RELEVANCE_ENTRY,
                    payload_sha256=payload_sha256,
                    expected_action=ControlAction.PREPARE_RELEVANCE_ENTRY,
                    execution_mode="RELEVANCE_RUNTIME",
                )
                prepared = self._relevance_workflow.prepare(
                    task_id=task_id,
                    evidence_manifest_id=source.search_manifest.manifest_id,
                    citation_verification_id=(source.citation_manifest.verification_id),
                    research_question_graph_id=provenance.research_question_graph_id,
                    research_question_node_id=provenance.research_question_node_id,
                    research_question=source.research_question,
                )
                workflow_id = str(prepared["run_state"]["workflow_id"])
                snapshot_payload = self._relevance_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="abstract_snapshot",
                )
                snapshot = RelevanceAbstractSnapshot.from_dict(snapshot_payload)
                snapshot_artifact = self._relevance_workflow_store.write_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="abstract_snapshot",
                    payload=snapshot_payload,
                )
                source_artifacts = source.source_artifacts()
                source_artifacts["relevance_abstract_snapshot"] = asdict(snapshot_artifact)
                entry = build_relevance_screening_entry(
                    task_id=task_id,
                    source_control_revision=source_state.control_revision,
                    control_session_id=source_state.session.control_session_id,
                    control_head_event_id=source_state.events[-1].event_id,
                    control_head_event_sha256=source.control_head_event_sha256,
                    evidence_entry_bundle_id=(source.evidence_entry.evidence_entry_bundle_id),
                    network_decision_id=(source.network_decision.decision.decision_id),
                    network_release_id=source.network_release.release.release_id,
                    network_attempt_id=source.network_attempt.context.attempt_id,
                    network_terminal_id=terminal.terminal_id,
                    research_question_node_sha256=(provenance.research_question_node_sha256),
                    source_artifacts=source_artifacts,
                    snapshot=snapshot,
                    capability_registry=self._capability_registry,
                    runtime_registry=self._relevance_runtime_registry,
                )
                bundle = self._relevance_entries.persist(entry)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="relevance_screening_entry",
                    child_result_id=entry.relevance_entry_id,
                    child_artifact=bundle.artifact_index_artifact,
                )
                return self._project_state(transaction.state())
        except (
            RelevanceEntryError,
            RelevanceEntrySourceError,
            RelevanceScreeningEntryStoreError,
            RelevanceScreeningError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def decide_research_task_relevance_model_access(
        self,
        *,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record exact abstract disclosure authority without invoking a model."""

        required = {
            "action",
            "researcher_id",
            "decision_reason",
            "confirmations",
            "model_plan",
        }
        if set(researcher_decision) != required:
            raise ResearchTaskCoordinatorActionError(
                "Relevance model-access decision has invalid fields"
            )
        confirmations = researcher_decision["confirmations"]
        model_plan = researcher_decision["model_plan"]
        if not isinstance(confirmations, Mapping) or not isinstance(model_plan, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "Relevance confirmations and model plan must be objects"
            )
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
                if entry_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance model access requires a bound entry"
                    )
                entry_bundle = self._relevance_entries.load(
                    task_id=task_id,
                    relevance_entry_id=str(entry_binding.child_result_id),
                )
                self._verify_current_relevance_runtime_identity(entry_bundle)
                preview = build_relevance_model_access_decision(
                    entry_bundle=entry_bundle,
                    action=str(researcher_decision["action"]),
                    researcher_id=str(researcher_decision["researcher_id"]),
                    decision_reason=str(researcher_decision["decision_reason"]),
                    confirmations={str(key): value for key, value in confirmations.items()},
                    model_plan={str(key): value for key, value in model_plan.items()},
                    decided_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = preview.to_dict()
                for field_name in (
                    "schema_version",
                    "relevance_access_decision_id",
                    "decision_sha256",
                    "decided_at_utc",
                ):
                    action_payload.pop(field_name)
                payload_sha256 = _payload_sha256(action_payload)
                existing_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_relevance_model_access_decision(
                        entry_bundle=entry_bundle,
                        action=preview.action,
                        researcher_id=preview.researcher_id,
                        decision_reason=preview.decision_reason,
                        confirmations=preview.confirmations,
                        model_plan=preview.to_dict()["model_plan"],
                        decided_at_utc=intent.occurred_at_utc,
                    )
                    existing = self._relevance_access.load_decision(
                        entry_bundle=entry_bundle,
                    )
                    if (
                        existing.decision != expected
                        or existing_binding.child_result_id != expected.relevance_access_decision_id
                        or existing_binding.child_artifact != existing.decision_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Relevance access decision differs from this replay"
                        )
                    if expected.action is RelevanceModelAccessAction.APPROVE:
                        release = build_relevance_execution_release(
                            entry_bundle=entry_bundle,
                            decision_bundle=existing,
                            source_control_revision=intent.control_revision,
                            source_control_event_sha256=control_event_sha256(intent),
                        )
                        self._relevance_access.persist_release(
                            entry_bundle=entry_bundle,
                            decision_bundle=existing,
                            release=release,
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "7.0.0"
                    or pending.action_type is not ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                intent = transaction.append_action_intent(
                    action_type=ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS,
                    payload_sha256=payload_sha256,
                    expected_action=ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS,
                    execution_mode="RELEVANCE_RUNTIME",
                    relevance_entry_id=entry_bundle.entry.relevance_entry_id,
                )
                decision = build_relevance_model_access_decision(
                    entry_bundle=entry_bundle,
                    action=preview.action,
                    researcher_id=preview.researcher_id,
                    decision_reason=preview.decision_reason,
                    confirmations=preview.confirmations,
                    model_plan=preview.to_dict()["model_plan"],
                    decided_at_utc=intent.occurred_at_utc,
                )
                decision_bundle = self._relevance_access.persist_decision(
                    entry_bundle=entry_bundle,
                    decision=decision,
                )
                if decision.action is RelevanceModelAccessAction.APPROVE:
                    release = build_relevance_execution_release(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        source_control_revision=intent.control_revision,
                        source_control_event_sha256=control_event_sha256(intent),
                    )
                    self._relevance_access.persist_release(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release=release,
                    )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="relevance_model_access_decision",
                    child_result_id=decision.relevance_access_decision_id,
                    child_artifact=decision_bundle.decision_artifact,
                )
                return self._project_state(transaction.state())
        except (
            RelevanceAccessError,
            RelevanceScreeningEntryStoreError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def cancel_research_task_relevance_model_access(
        self,
        *,
        task_id: str,
        cancellation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Irreversibly cancel one approved release before Proposal intent."""

        required = {
            "researcher_id",
            "cancellation_reason",
            "confirmation",
        }
        if set(cancellation) != required or not isinstance(
            cancellation.get("confirmation"), Mapping
        ):
            raise ResearchTaskCoordinatorActionError(
                "Relevance access cancellation has invalid fields"
            )
        confirmation = cancellation["confirmation"]
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance cancellation requires an approved access decision"
                    )
                pending = state.pending_action_intent
                if (
                    ControlAction.EXECUTE_RELEVANCE_PROPOSAL in bindings
                    or pending is not None
                    and pending.action_type is ControlAction.EXECUTE_RELEVANCE_PROPOSAL
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Consumed Relevance access cannot be cancelled"
                    )
                entry_bundle = self._relevance_entries.load(
                    task_id=task_id,
                    relevance_entry_id=str(entry_binding.child_result_id),
                )
                self._verify_current_relevance_runtime_identity(entry_bundle)
                decision_bundle = self._relevance_access.load_decision(
                    entry_bundle=entry_bundle,
                )
                decision = decision_bundle.decision
                if decision.action is not RelevanceModelAccessAction.APPROVE:
                    raise ResearchTaskCoordinatorActionError(
                        "Rejected Relevance access has no release to cancel"
                    )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_relevance_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._relevance_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=release.relevance_execution_release_id,
                )
                preview = build_relevance_model_access_cancellation(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    researcher_id=str(cancellation["researcher_id"]),
                    cancellation_reason=str(cancellation["cancellation_reason"]),
                    confirmation={str(key): value for key, value in confirmation.items()},
                    cancelled_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = preview.to_dict()
                for field_name in (
                    "schema_version",
                    "relevance_access_cancellation_id",
                    "cancellation_sha256",
                    "cancelled_at_utc",
                ):
                    action_payload.pop(field_name)
                payload_sha256 = _payload_sha256(action_payload)
                existing_binding = bindings.get(ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_relevance_model_access_cancellation(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release_bundle=release_bundle,
                        researcher_id=preview.researcher_id,
                        cancellation_reason=preview.cancellation_reason,
                        confirmation=preview.confirmation,
                        cancelled_at_utc=intent.occurred_at_utc,
                    )
                    existing = self._relevance_access.load_cancellation(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release_bundle=release_bundle,
                    )
                    if (
                        existing.cancellation != expected
                        or existing_binding.child_result_id
                        != expected.relevance_access_cancellation_id
                        or existing_binding.child_artifact != existing.cancellation_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Relevance cancellation differs from this replay"
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "7.0.0"
                    or pending.action_type is not ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                intent = transaction.append_action_intent(
                    action_type=ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
                    payload_sha256=payload_sha256,
                    expected_action=ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
                    execution_mode="RELEVANCE_RUNTIME",
                    relevance_entry_id=entry_bundle.entry.relevance_entry_id,
                    relevance_access_decision_id=(decision.relevance_access_decision_id),
                    relevance_execution_release_sha256=(release.relevance_execution_release_sha256),
                )
                cancellation_record = build_relevance_model_access_cancellation(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    researcher_id=preview.researcher_id,
                    cancellation_reason=preview.cancellation_reason,
                    confirmation=preview.confirmation,
                    cancelled_at_utc=intent.occurred_at_utc,
                )
                cancellation_bundle = self._relevance_access.persist_cancellation(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    cancellation=cancellation_record,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="relevance_model_access_cancellation",
                    child_result_id=(cancellation_record.relevance_access_cancellation_id),
                    child_artifact=cancellation_bundle.cancellation_artifact,
                )
                return self._project_state(transaction.state())
        except (
            RelevanceAccessError,
            RelevanceScreeningEntryStoreError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_relevance_proposal_action(
        self,
        *,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one approved Proposal handoff and consume its single-use release."""

        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS in bindings:
                    raise ResearchTaskCoordinatorActionError(
                        "Cancelled Relevance access cannot prepare a Proposal"
                    )
                if ControlAction.EXECUTE_RELEVANCE_PROPOSAL in bindings:
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "7.0.0"
                    or pending.action_type is not ControlAction.EXECUTE_RELEVANCE_PROPOSAL
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance Proposal requires approved model access"
                    )
                entry_bundle = self._relevance_entries.load(
                    task_id=task_id,
                    relevance_entry_id=str(entry_binding.child_result_id),
                )
                self._verify_current_relevance_runtime_identity(entry_bundle)
                decision_bundle = self._relevance_access.load_decision(
                    entry_bundle=entry_bundle,
                )
                decision = decision_bundle.decision
                if decision.action is not RelevanceModelAccessAction.APPROVE:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance Proposal lacks access approval"
                    )
                allowed_executors = tuple(
                    item.executor_identity_sha256
                    for item in decision.model_plan["RelevanceProposal"]
                )
                if executor_identity not in allowed_executors:
                    raise ResearchTaskCoordinatorActionError(
                        "RELEVANCE_STAGE_EXECUTOR_NOT_APPROVED"
                    )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_relevance_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._relevance_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=release.relevance_execution_release_id,
                )
                snapshot_payload = self._relevance_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=entry_bundle.entry.relevance_workflow_id,
                    artifact_type="abstract_snapshot",
                )
                snapshot = RelevanceAbstractSnapshot.from_dict(snapshot_payload)
                snapshot_artifact = entry_bundle.entry.source_artifacts[
                    "relevance_abstract_snapshot"
                ]
                context_packet = relevance_proposal_model_request(snapshot)
                context_payload_sha256 = _payload_sha256(context_packet)
                attempt_id = (
                    "relevance_attempt_"
                    + _payload_sha256(
                        {
                            "task_id": task_id,
                            "relevance_entry_id": entry_bundle.entry.relevance_entry_id,
                            "relevance_access_decision_id": (decision.relevance_access_decision_id),
                            "relevance_execution_release_sha256": (
                                release.relevance_execution_release_sha256
                            ),
                            "model_plan_sha256": decision.model_plan_sha256,
                        }
                    )[:16]
                )
                identity_options = {
                    "execution_mode": "RELEVANCE_RUNTIME",
                    "model_executor_identity_sha256": executor_identity,
                    "relevance_entry_id": entry_bundle.entry.relevance_entry_id,
                    "relevance_access_decision_id": (decision.relevance_access_decision_id),
                    "relevance_attempt_id": attempt_id,
                    "relevance_execution_release_sha256": (
                        release.relevance_execution_release_sha256
                    ),
                }
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    payload_sha256=context_payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    **identity_options,
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                request = build_relevance_model_action_request(
                    task_id=task_id,
                    control_session_id=state.session.control_session_id,
                    action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=context_payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    action_predecessor_artifact=release_bundle.release_artifact,
                    registry_identities={
                        "capability_descriptor": (entry_bundle.entry.capability_descriptor_sha256),
                        "relevance_runtime_registry": (
                            entry_bundle.entry.relevance_runtime_registry_sha256
                        ),
                        "review_mapper_truth_table": (
                            entry_bundle.entry.review_mapper_truth_table_sha256
                        ),
                    },
                    preexisting_result_ids=(),
                    model_executor_identity_sha256=executor_identity,
                    relevance_entry_id=entry_bundle.entry.relevance_entry_id,
                    relevance_entry_artifact=entry_bundle.entry_artifact,
                    relevance_access_decision_id=(decision.relevance_access_decision_id),
                    relevance_access_decision_artifact=(decision_bundle.decision_artifact),
                    relevance_execution_release_sha256=(release.relevance_execution_release_sha256),
                    relevance_execution_release_artifact=(release_bundle.release_artifact),
                    relevance_workflow_id=(entry_bundle.entry.relevance_workflow_id),
                    approved_stage_executor_identities=allowed_executors,
                    model_plan_sha256=decision.model_plan_sha256,
                    independent_review_minimum=(decision.independent_review_minimum),
                    external_data_artifact=snapshot_artifact,
                    review_mapper_name=entry_bundle.entry.review_mapper_name,
                    review_mapper_version=entry_bundle.entry.review_mapper_version,
                    review_mapper_truth_table_sha256=(
                        entry_bundle.entry.review_mapper_truth_table_sha256
                    ),
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    payload_sha256=context_payload_sha256,
                    expected_action=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    model_action_request_artifact=request_artifact,
                    **identity_options,
                )
                return {
                    "schema_version": "0.3.0",
                    "status": "RELEVANCE_PROPOSAL_MODEL_RESULT_REQUIRED",
                    "task_id": task_id,
                    "control_revision": transaction.state().control_revision,
                    "action_type": ControlAction.EXECUTE_RELEVANCE_PROPOSAL.value,
                    "action_key_sha256": intent.action_key_sha256,
                    "child_attempt_label": intent.child_attempt_label,
                    "relevance_attempt_id": attempt_id,
                    "model_action_request": request,
                    "model_action_request_artifact": request_artifact,
                    "context_packet": context_packet,
                    "expected_stage_names": list(request["expected_stage_names"]),
                    "release_consumed": True,
                    "no_network": True,
                    "instructions": (
                        "Run only RelevanceProposal with the approved executor, then "
                        "return its structured output for local deterministic validation."
                    ),
                }
        except (
            ModelActionHandoffError,
            RelevanceAccessError,
            RelevanceScreeningEntryStoreError,
            RelevanceScreeningError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_relevance_proposal_result(
        self,
        *,
        task_id: str,
        proposal_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt one exact Host Proposal and create the local deterministic check."""

        try:
            proposal = RelevanceProposal.from_dict(dict(proposal_output))
            normalized_host = normalize_relevance_proposal_host_assertion(host_assertion)
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                existing_binding = bindings.get(ControlAction.EXECUTE_RELEVANCE_PROPOSAL)
                if existing_binding is not None:
                    stored = self._relevance_proposals.load(
                        task_id=task_id,
                        bundle_id=str(existing_binding.child_result_id),
                    )
                    stored_proposal = self._relevance_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=stored.bundle.relevance_workflow_id,
                        artifact_type="relevance_proposal",
                    )
                    if (
                        stored_proposal != proposal.to_dict()
                        or stored.bundle.proposal_host_assertion != normalized_host
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Relevance Proposal differs from this replay"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "7.0.0"
                    or intent.action_type is not ControlAction.EXECUTE_RELEVANCE_PROPOSAL
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "No exact Relevance Proposal action is awaiting a result"
                    )
                request, request_artifact = self._load_relevance_host_request(
                    state=state,
                    intent=intent,
                )
                entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance Proposal lacks its entry or access decision"
                    )
                entry_bundle = self._relevance_entries.load(
                    task_id=task_id,
                    relevance_entry_id=str(entry_binding.child_result_id),
                )
                self._verify_current_relevance_runtime_identity(entry_bundle)
                decision_bundle = self._relevance_access.load_decision(
                    entry_bundle=entry_bundle,
                )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_relevance_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._relevance_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=release.relevance_execution_release_id,
                )
                if (
                    proposal.workflow_id != entry_bundle.entry.relevance_workflow_id
                    or len(proposal.records) != entry_bundle.entry.record_count
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Proposal output differs from the frozen entry"
                    )
                verify_relevance_proposal_host_result_authority(
                    proposal=proposal,
                    host_assertion=normalized_host,
                    request=request,
                    decision_bundle=decision_bundle,
                )
                advanced = self._relevance_workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=entry_bundle.entry.relevance_workflow_id,
                    relevance_proposal=proposal.to_dict(),
                )
                if advanced.get("status") != ("RELEVANCE_SCIENTIFIC_REVIEW_REQUIRED"):
                    raise ResearchTaskCoordinatorActionError(
                        "Local Proposal validation did not reach scientific review"
                    )
                persisted_proposal = self._relevance_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=entry_bundle.entry.relevance_workflow_id,
                    artifact_type="relevance_proposal",
                )
                deterministic_check = self._relevance_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=entry_bundle.entry.relevance_workflow_id,
                    artifact_type="deterministic_check",
                )
                if persisted_proposal != proposal.to_dict():
                    raise ResearchTaskCoordinatorActionError(
                        "Persisted Proposal differs from the adopted Host output"
                    )
                proposal_artifact = asdict(
                    self._relevance_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=entry_bundle.entry.relevance_workflow_id,
                        artifact_type="relevance_proposal",
                        payload=persisted_proposal,
                    )
                )
                check_artifact = asdict(
                    self._relevance_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=entry_bundle.entry.relevance_workflow_id,
                        artifact_type="deterministic_check",
                        payload=deterministic_check,
                    )
                )
                bundle = build_relevance_proposal_bundle(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    proposal=proposal,
                    proposal_artifact=proposal_artifact,
                    deterministic_check=deterministic_check,
                    deterministic_check_artifact=check_artifact,
                    host_assertion=normalized_host,
                )
                stored = self._relevance_proposals.persist(bundle)
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type="relevance_proposal_bundle",
                    child_result_id=bundle.relevance_proposal_bundle_id,
                    child_artifact=stored.artifact_index_artifact,
                    stage_receipts=(
                        {
                            **normalized_host,
                            "source_payload_sha256": request["context_payload_sha256"],
                            "predecessor_result_sha256": None,
                            "structured_result_sha256": (stored.artifact_index_artifact["sha256"]),
                        },
                    ),
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="relevance_proposal_bundle",
                    child_result_id=bundle.relevance_proposal_bundle_id,
                    child_artifact=stored.artifact_index_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            RelevanceAccessError,
            RelevanceProposalBundleError,
            RelevanceScreeningEntryStoreError,
            RelevanceScreeningError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_relevance_scientific_review_action(
        self,
        *,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one blind review request after a bound local Proposal check."""

        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW in bindings:
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "7.0.0"
                    or pending.action_type is not ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
                proposal_binding = bindings.get(ControlAction.EXECUTE_RELEVANCE_PROPOSAL)
                if entry_binding is None or decision_binding is None or proposal_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Blind review requires a bound Proposal and local check"
                    )
                if proposal_binding.child_result_type == ("relevance_attempt_failure_terminal"):
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance attempt is hard-blocked and requires a new task"
                    )
                entry_bundle = self._relevance_entries.load(
                    task_id=task_id,
                    relevance_entry_id=str(entry_binding.child_result_id),
                )
                self._verify_current_relevance_runtime_identity(entry_bundle)
                decision_bundle = self._relevance_access.load_decision(
                    entry_bundle=entry_bundle,
                )
                decision = decision_bundle.decision
                allowed_executors = tuple(
                    item.executor_identity_sha256
                    for item in decision.model_plan["RelevanceScientificReview"]
                )
                if executor_identity not in allowed_executors:
                    raise ResearchTaskCoordinatorActionError(
                        "RELEVANCE_STAGE_EXECUTOR_NOT_APPROVED"
                    )
                proposal_bundle = self._relevance_proposals.load(
                    task_id=task_id,
                    bundle_id=str(proposal_binding.child_result_id),
                )
                if (
                    proposal_binding.child_artifact != proposal_bundle.artifact_index_artifact
                    or proposal_bundle.bundle.relevance_entry_id
                    != entry_bundle.entry.relevance_entry_id
                    or proposal_bundle.bundle.relevance_access_decision_id
                    != decision.relevance_access_decision_id
                    or proposal_bundle.bundle.stage_completion
                    != {
                        "RelevanceProposal": "PASS",
                        "LocalDeterministicCheck": "PASS",
                        "RelevanceScientificReview": "PENDING",
                    }
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Bound Proposal is not eligible for blind review"
                    )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_relevance_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._relevance_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=release.relevance_execution_release_id,
                )
                snapshot_payload = self._relevance_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=entry_bundle.entry.relevance_workflow_id,
                    artifact_type="abstract_snapshot",
                )
                snapshot = RelevanceAbstractSnapshot.from_dict(snapshot_payload)
                context_packet = relevance_blind_review_model_request(snapshot)
                context_payload_sha256 = _payload_sha256(context_packet)
                attempt_id = proposal_bundle.bundle.relevance_attempt_id
                identity_options = {
                    "execution_mode": "RELEVANCE_RUNTIME",
                    "model_executor_identity_sha256": executor_identity,
                    "relevance_entry_id": entry_bundle.entry.relevance_entry_id,
                    "relevance_access_decision_id": (decision.relevance_access_decision_id),
                    "relevance_attempt_id": attempt_id,
                    "relevance_execution_release_sha256": (
                        release.relevance_execution_release_sha256
                    ),
                    "relevance_proposal_bundle_id": (
                        proposal_bundle.bundle.relevance_proposal_bundle_id
                    ),
                }
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW),
                    payload_sha256=context_payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    **identity_options,
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                request = build_relevance_model_action_request(
                    task_id=task_id,
                    control_session_id=state.session.control_session_id,
                    action_type=(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW),
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=context_payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    action_predecessor_artifact=(proposal_bundle.artifact_index_artifact),
                    registry_identities={
                        "capability_descriptor": (entry_bundle.entry.capability_descriptor_sha256),
                        "relevance_runtime_registry": (
                            entry_bundle.entry.relevance_runtime_registry_sha256
                        ),
                        "review_mapper_truth_table": (
                            entry_bundle.entry.review_mapper_truth_table_sha256
                        ),
                    },
                    preexisting_result_ids=(proposal_bundle.bundle.relevance_proposal_bundle_id,),
                    model_executor_identity_sha256=executor_identity,
                    relevance_entry_id=entry_bundle.entry.relevance_entry_id,
                    relevance_entry_artifact=entry_bundle.entry_artifact,
                    relevance_access_decision_id=(decision.relevance_access_decision_id),
                    relevance_access_decision_artifact=(decision_bundle.decision_artifact),
                    relevance_execution_release_sha256=(release.relevance_execution_release_sha256),
                    relevance_execution_release_artifact=(release_bundle.release_artifact),
                    relevance_workflow_id=(entry_bundle.entry.relevance_workflow_id),
                    approved_stage_executor_identities=allowed_executors,
                    model_plan_sha256=decision.model_plan_sha256,
                    independent_review_minimum=(decision.independent_review_minimum),
                    external_data_artifact=(
                        entry_bundle.entry.source_artifacts["relevance_abstract_snapshot"]
                    ),
                    review_mapper_name=entry_bundle.entry.review_mapper_name,
                    review_mapper_version=entry_bundle.entry.review_mapper_version,
                    review_mapper_truth_table_sha256=(
                        entry_bundle.entry.review_mapper_truth_table_sha256
                    ),
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW),
                    payload_sha256=context_payload_sha256,
                    expected_action=(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW),
                    model_action_request_artifact=request_artifact,
                    **identity_options,
                )
                return {
                    "schema_version": "0.3.0",
                    "status": "RELEVANCE_SCIENTIFIC_REVIEW_MODEL_RESULT_REQUIRED",
                    "task_id": task_id,
                    "control_revision": transaction.state().control_revision,
                    "action_type": (ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW.value),
                    "action_key_sha256": intent.action_key_sha256,
                    "child_attempt_label": intent.child_attempt_label,
                    "relevance_attempt_id": attempt_id,
                    "model_action_request": request,
                    "model_action_request_artifact": request_artifact,
                    "context_packet": context_packet,
                    "expected_stage_names": list(request["expected_stage_names"]),
                    "blind_to_proposal": True,
                    "no_network": True,
                    "instructions": (
                        "Run only the blind RelevanceScientificReview with the "
                        "approved executor; do not expose prior Proposal fields."
                    ),
                }
        except (
            ModelActionHandoffError,
            RelevanceAccessError,
            RelevanceProposalBundleError,
            RelevanceScreeningEntryStoreError,
            RelevanceScreeningError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_relevance_scientific_review_result(
        self,
        *,
        task_id: str,
        blind_assessment_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt one blind review, map it locally and bind a closed result."""

        try:
            assessment = RelevanceBlindScientificAssessment.from_dict(dict(blind_assessment_output))
            normalized_host = normalize_relevance_host_assertion(
                host_assertion,
                expected_stage_name="RelevanceScientificReview",
            )
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                existing_binding = bindings.get(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW)
                if existing_binding is not None:
                    stored = self._relevance_results.load(
                        task_id=task_id,
                        result_id=str(existing_binding.child_result_id),
                    )
                    stored_assessment = self._relevance_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=str(stored.bundle["relevance_workflow_id"]),
                        artifact_type=("relevance_blind_scientific_assessment"),
                    )
                    if (
                        stored_assessment != assessment.to_dict()
                        or stored.bundle["review_host_assertion"] != normalized_host
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Relevance review differs from this replay"
                        )
                    return self._project_state(state)

                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "7.0.0"
                    or intent.action_type is not ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "No exact Relevance scientific review action is awaiting a result"
                    )
                request, request_artifact = self._load_relevance_host_request(
                    state=state,
                    intent=intent,
                )
                entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
                proposal_binding = bindings.get(ControlAction.EXECUTE_RELEVANCE_PROPOSAL)
                if entry_binding is None or decision_binding is None or proposal_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance review lacks its exact predecessors"
                    )
                entry_bundle = self._relevance_entries.load(
                    task_id=task_id,
                    relevance_entry_id=str(entry_binding.child_result_id),
                )
                self._verify_current_relevance_runtime_identity(entry_bundle)
                decision_bundle = self._relevance_access.load_decision(
                    entry_bundle=entry_bundle,
                )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_relevance_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._relevance_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=release.relevance_execution_release_id,
                )
                proposal_bundle = self._relevance_proposals.load(
                    task_id=task_id,
                    bundle_id=str(proposal_binding.child_result_id),
                )
                if (
                    proposal_binding.child_artifact != proposal_bundle.artifact_index_artifact
                    or intent.relevance_proposal_bundle_id
                    != proposal_bundle.bundle.relevance_proposal_bundle_id
                    or intent.relevance_attempt_id != proposal_bundle.bundle.relevance_attempt_id
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Bound Proposal differs from the blind review intent"
                    )

                snapshot = RelevanceAbstractSnapshot.from_dict(
                    self._relevance_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=entry_bundle.entry.relevance_workflow_id,
                        artifact_type="abstract_snapshot",
                    )
                )
                proposal = RelevanceProposal.from_dict(
                    self._relevance_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=entry_bundle.entry.relevance_workflow_id,
                        artifact_type="relevance_proposal",
                    )
                )
                validate_blind_assessment(
                    snapshot=snapshot,
                    assessment=assessment,
                )
                normalized_host, independence_assurance = verify_blind_review_host_authority(
                    assessment=assessment,
                    host_assertion=normalized_host,
                    request=request,
                    decision_bundle=decision_bundle,
                    proposal_bundle=proposal_bundle,
                )
                mapped_review = map_blind_assessment_to_scientific_review(
                    proposal=proposal,
                    assessment=assessment,
                )

                assessment_artifact = asdict(
                    self._relevance_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=entry_bundle.entry.relevance_workflow_id,
                        artifact_type=("relevance_blind_scientific_assessment"),
                        payload=assessment.to_dict(),
                    )
                )
                advanced = self._relevance_workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=entry_bundle.entry.relevance_workflow_id,
                    scientific_review=mapped_review.to_dict(),
                )
                if advanced.get("status") not in {"APPROVED", "BLOCKED"}:
                    raise ResearchTaskCoordinatorActionError(
                        "Scientific review did not produce a terminal manifest"
                    )
                persisted_review = self._relevance_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=entry_bundle.entry.relevance_workflow_id,
                    artifact_type="scientific_review",
                )
                if persisted_review != mapped_review.to_dict():
                    raise ResearchTaskCoordinatorActionError(
                        "Persisted scientific review differs from local mapping"
                    )
                scientific_review_artifact = asdict(
                    self._relevance_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=entry_bundle.entry.relevance_workflow_id,
                        artifact_type="scientific_review",
                        payload=persisted_review,
                    )
                )
                manifest = RelevanceScreeningManifest.from_dict(
                    dict(advanced["relevance_screening_manifest"])
                )
                manifest_artifact = asdict(
                    self._relevance_workflow_store.persist_manifest(manifest)
                )
                manifest_index_artifact = asdict(
                    self._relevance_workflow_store.manifest_artifact_index_reference(manifest)
                )

                proposal_intent = self._source_intent(state, proposal_binding)
                proposal_request, proposal_request_artifact = self._load_relevance_host_request(
                    state=state,
                    intent=proposal_intent,
                )
                proposal_receipt_artifact = proposal_binding.model_action_receipt_artifact
                if proposal_receipt_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Bound Proposal omitted its Host receipt"
                    )
                proposal_receipt_payload = self._control.verify_child_artifact(
                    task_id=task_id,
                    artifact=proposal_receipt_artifact,
                )
                proposal_receipt, authoritative_proposal_receipt_artifact = (
                    self._model_actions.load_receipt(
                        task_id=task_id,
                        model_action_receipt_id=str(
                            proposal_receipt_payload.get("model_action_receipt_id", "")
                        ),
                    )
                )
                expected_proposal_receipt = build_model_action_receipt(
                    request=proposal_request,
                    request_artifact=proposal_request_artifact,
                    source_action_intent=proposal_intent,
                    child_result_type="relevance_proposal_bundle",
                    child_result_id=(proposal_bundle.bundle.relevance_proposal_bundle_id),
                    child_artifact=proposal_bundle.artifact_index_artifact,
                    stage_receipts=proposal_receipt["stage_receipts"],
                )
                if (
                    proposal_receipt != proposal_receipt_payload
                    or authoritative_proposal_receipt_artifact != proposal_receipt_artifact
                    or expected_proposal_receipt != proposal_receipt
                    or proposal_receipt["child_result_id"]
                    != proposal_bundle.bundle.relevance_proposal_bundle_id
                    or proposal_receipt["child_artifact"] != proposal_bundle.artifact_index_artifact
                ):
                    raise ResearchTaskCoordinatorActionError("Bound Proposal Host receipt drifted")

                result = build_relevance_result_bundle(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    proposal_bundle=proposal_bundle,
                    proposal_request_artifact=proposal_request_artifact,
                    proposal_receipt_artifact=proposal_receipt_artifact,
                    review_request=request,
                    review_request_artifact=request_artifact,
                    review_intent=intent,
                    assessment=assessment,
                    assessment_artifact=assessment_artifact,
                    mapped_review=mapped_review,
                    scientific_review_artifact=scientific_review_artifact,
                    manifest=manifest,
                    manifest_artifact=manifest_artifact,
                    manifest_index_artifact=manifest_index_artifact,
                    review_host_assertion=normalized_host,
                    actual_independence_assurance=independence_assurance,
                )
                stored = self._relevance_results.persist(result)
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type="relevance_result_bundle",
                    child_result_id=result["relevance_result_bundle_id"],
                    child_artifact=stored.artifact_index_artifact,
                    stage_receipts=(
                        {
                            **normalized_host,
                            "source_payload_sha256": request["context_payload_sha256"],
                            "predecessor_result_sha256": None,
                            "structured_result_sha256": (stored.artifact_index_artifact["sha256"]),
                            "independence_assurance": (independence_assurance),
                        },
                    ),
                    independence_predecessor=(proposal_bundle.bundle.proposal_host_assertion),
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="relevance_result_bundle",
                    child_result_id=result["relevance_result_bundle_id"],
                    child_artifact=stored.artifact_index_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            RelevanceAccessError,
            RelevanceBlindAssessmentError,
            RelevanceProposalBundleError,
            RelevanceResultBundleError,
            RelevanceScreeningEntryStoreError,
            RelevanceScreeningError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_relevance_attempt_failure(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        failure_report: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Hard-block one pending Relevance Host action without a fake receipt."""

        required = {
            "failure_class",
            "failure_reason",
            "confirmation",
        }
        if (
            set(failure_report) != required
            or not isinstance(failure_report.get("confirmation"), Mapping)
            or not isinstance(failure_report.get("failure_class"), str)
            or not isinstance(failure_report.get("failure_reason"), str)
        ):
            raise ResearchTaskCoordinatorActionError(
                "Relevance Host failure report has invalid fields"
            )
        confirmation = failure_report["confirmation"]
        assert isinstance(confirmation, Mapping)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                if state.control_revision != expected_control_revision or not re.fullmatch(
                    r"[0-9a-f]{64}",
                    expected_action_key_sha256,
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance hard block authority is stale or invalid"
                    )
                failure_bindings = [
                    event
                    for event in state.events
                    if event.event_kind is ControlEventKind.ACTION_BINDING
                    and event.child_result_type == "relevance_attempt_failure_terminal"
                ]
                if len(failure_bindings) > 1:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance task has multiple hard-block terminals"
                    )
                if failure_bindings:
                    binding = failure_bindings[0]
                    intent = self._source_intent(state, binding)
                    if intent.action_key_sha256 != expected_action_key_sha256:
                        raise ResearchTaskCoordinatorActionError(
                            "Relevance hard block action key is stale"
                        )
                    request, request_artifact = self._load_relevance_host_request(
                        state=state,
                        intent=intent,
                    )
                    stored = self._relevance_failure_terminals.load(
                        source_action_intent=intent,
                        request=request,
                        request_artifact=request_artifact,
                    )
                    expected = build_relevance_attempt_failure_terminal(
                        source_action_intent=intent,
                        request=request,
                        request_artifact=request_artifact,
                        failure_class=str(failure_report["failure_class"]),
                        failure_reason=str(failure_report["failure_reason"]),
                        confirmation={str(key): value for key, value in confirmation.items()},
                        recorded_at_utc=stored.terminal.recorded_at_utc,
                    )
                    if (
                        stored.terminal != expected
                        or binding.child_result_id != expected.relevance_failure_terminal_id
                        or binding.child_artifact != stored.terminal_artifact
                        or binding.model_action_receipt_artifact is not None
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Relevance hard block differs from this replay"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "7.0.0"
                    or intent.action_type
                    not in {
                        ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                    }
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A pending Relevance Host action is required for hard block"
                    )
                if intent.action_key_sha256 != expected_action_key_sha256:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance hard block action key is stale"
                    )
                request, request_artifact = self._load_relevance_host_request(
                    state=state,
                    intent=intent,
                )
                stored = self._relevance_failure_terminals.load_if_present(
                    source_action_intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                )
                if stored is None:
                    terminal = build_relevance_attempt_failure_terminal(
                        source_action_intent=intent,
                        request=request,
                        request_artifact=request_artifact,
                        failure_class=str(failure_report["failure_class"]),
                        failure_reason=str(failure_report["failure_reason"]),
                        confirmation={str(key): value for key, value in confirmation.items()},
                        recorded_at_utc=_runtime_timestamp(self._now),
                    )
                    stored = self._relevance_failure_terminals.persist(
                        terminal=terminal,
                        source_action_intent=intent,
                        request=request,
                        request_artifact=request_artifact,
                    )
                else:
                    expected = build_relevance_attempt_failure_terminal(
                        source_action_intent=intent,
                        request=request,
                        request_artifact=request_artifact,
                        failure_class=str(failure_report["failure_class"]),
                        failure_reason=str(failure_report["failure_reason"]),
                        confirmation={str(key): value for key, value in confirmation.items()},
                        recorded_at_utc=stored.terminal.recorded_at_utc,
                    )
                    if stored.terminal != expected:
                        raise ResearchTaskCoordinatorActionError(
                            "Persisted Relevance hard block differs from this replay"
                        )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="relevance_attempt_failure_terminal",
                    child_result_id=(stored.terminal.relevance_failure_terminal_id),
                    child_artifact=stored.terminal_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ModelActionHandoffError,
            RelevanceAttemptFailureTerminalError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def decide_research_task_relevance_result(
        self,
        *,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Accept or reject one exact closed Relevance result."""

        required = {
            "action",
            "researcher_id",
            "decision_reason",
            "confirmations",
        }
        if set(researcher_decision) != required or not isinstance(
            researcher_decision.get("confirmations"), Mapping
        ):
            raise ResearchTaskCoordinatorActionError("Relevance result decision has invalid fields")
        confirmations = researcher_decision["confirmations"]
        assert isinstance(confirmations, Mapping)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                result_binding = bindings.get(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW)
                if result_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance result decision requires a bound result"
                    )
                if result_binding.child_result_type == ("relevance_attempt_failure_terminal"):
                    raise ResearchTaskCoordinatorActionError(
                        "Relevance attempt is hard-blocked and requires a new task"
                    )
                result_bundle, _, _ = self._load_bound_relevance_result(
                    state=state,
                    bindings=bindings,
                )
                preview = build_relevance_result_researcher_decision(
                    result_bundle=result_bundle,
                    action=str(researcher_decision["action"]),
                    researcher_id=str(researcher_decision["researcher_id"]),
                    decision_reason=str(researcher_decision["decision_reason"]),
                    confirmations={str(key): value for key, value in confirmations.items()},
                    decided_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = preview.to_dict()
                for field_name in (
                    "schema_version",
                    "relevance_result_decision_id",
                    "decision_sha256",
                    "decided_at_utc",
                ):
                    action_payload.pop(field_name)
                payload_sha256 = _payload_sha256(action_payload)
                existing_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_RESULT)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_relevance_result_researcher_decision(
                        result_bundle=result_bundle,
                        action=preview.action,
                        researcher_id=preview.researcher_id,
                        decision_reason=preview.decision_reason,
                        confirmations=preview.confirmations,
                        decided_at_utc=intent.occurred_at_utc,
                    )
                    existing = self._relevance_result_decisions.load(
                        result_bundle=result_bundle,
                    )
                    if (
                        existing.decision != expected
                        or existing_binding.child_result_id != expected.relevance_result_decision_id
                        or existing_binding.child_artifact != existing.decision_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Relevance result decision differs from this replay"
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "7.0.0"
                    or pending.action_type is not ControlAction.DECIDE_RELEVANCE_RESULT
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                result = result_bundle.bundle
                intent = transaction.append_action_intent(
                    action_type=ControlAction.DECIDE_RELEVANCE_RESULT,
                    payload_sha256=payload_sha256,
                    expected_action=ControlAction.DECIDE_RELEVANCE_RESULT,
                    execution_mode="RELEVANCE_RUNTIME",
                    relevance_entry_id=str(result["relevance_entry_id"]),
                    relevance_access_decision_id=str(result["relevance_access_decision_id"]),
                    relevance_attempt_id=str(result["relevance_attempt_id"]),
                    relevance_execution_release_sha256=str(
                        result["relevance_execution_release_sha256"]
                    ),
                    relevance_proposal_bundle_id=str(result["relevance_proposal_bundle_id"]),
                    relevance_result_bundle_id=str(result["relevance_result_bundle_id"]),
                )
                decision = build_relevance_result_researcher_decision(
                    result_bundle=result_bundle,
                    action=preview.action,
                    researcher_id=preview.researcher_id,
                    decision_reason=preview.decision_reason,
                    confirmations=preview.confirmations,
                    decided_at_utc=intent.occurred_at_utc,
                )
                decision_bundle = self._relevance_result_decisions.persist(
                    result_bundle=result_bundle,
                    decision=decision,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="relevance_result_researcher_decision",
                    child_result_id=decision.relevance_result_decision_id,
                    child_artifact=decision_bundle.decision_artifact,
                )
                return self._project_state(transaction.state())
        except (
            RelevanceResultBundleError,
            RelevanceResultDecisionError,
            ResearchTaskControlStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_explicit_claim_entry(
        self,
        *,
        task_id: str,
    ) -> dict[str, Any]:
        """Bind the exact accepted M4i result to one local M4j entry."""

        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY in bindings:
                    return self._project_state(state)
                relevance_decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_RESULT)
                if relevance_decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim entry requires an accepted Relevance result"
                    )
                result_bundle, _, _ = self._load_bound_relevance_result(
                    state=state,
                    bindings=bindings,
                )
                result_decision_bundle = self._relevance_result_decisions.load(
                    result_bundle=result_bundle
                )
                result_decision = result_decision_bundle.decision
                if (
                    relevance_decision_binding.child_result_type
                    != "relevance_result_researcher_decision"
                    or relevance_decision_binding.child_result_id
                    != result_decision.relevance_result_decision_id
                    or relevance_decision_binding.child_artifact
                    != result_decision_bundle.decision_artifact
                    or result_decision.action is not RelevanceResultAction.ACCEPT
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim entry source is not the exact accepted M4i result"
                    )
                entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
                if entry_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Accepted Relevance result lacks its entry"
                    )
                relevance_entry_bundle = self._relevance_entries.load(
                    task_id=task_id,
                    relevance_entry_id=str(entry_binding.child_result_id),
                )
                self._verify_current_relevance_runtime_identity(relevance_entry_bundle)
                result = result_bundle.bundle
                attempt_label = (
                    "m4j-managed-" + str(result["relevance_result_bundle_id"]).rsplit("_", 1)[-1]
                )
                inner_workflow_id = explicit_claim_workflow_id(
                    task_id=task_id,
                    relevance_workflow_id=str(result["relevance_workflow_id"]),
                    relevance_screening_id=str(result["screening_id"]),
                    attempt_label=attempt_label,
                )
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "8.0.0"
                    or pending.action_type is not ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY
                    or pending.explicit_claim_inner_workflow_id != inner_workflow_id
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                source_events = state.events[:-1] if pending is not None else state.events
                source_head = source_events[-1]
                action_payload = {
                    "schema_version": "0.1.0",
                    "task_id": task_id,
                    "control_session_id": state.session.control_session_id,
                    "source_control_revision": source_head.control_revision,
                    "source_control_event_id": source_head.event_id,
                    "source_control_event_sha256": control_event_sha256(source_head),
                    "relevance_result_bundle_id": result["relevance_result_bundle_id"],
                    "relevance_result_bundle_sha256": result["bundle_sha256"],
                    "relevance_result_decision_id": (result_decision.relevance_result_decision_id),
                    "relevance_result_decision_sha256": (result_decision.decision_sha256),
                    "inner_explicit_claim_workflow_id": inner_workflow_id,
                }
                intent = transaction.append_action_intent(
                    action_type=ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
                    execution_mode="EXPLICIT_CLAIM_RUNTIME",
                    explicit_claim_inner_workflow_id=inner_workflow_id,
                )
                prepared = self._explicit_claim_workflow.prepare(
                    task_id=task_id,
                    relevance_workflow_id=str(result["relevance_workflow_id"]),
                    relevance_screening_id=str(result["screening_id"]),
                    attempt_label=attempt_label,
                )
                prepared_workflow_id = str(prepared["model_request"]["task_context"]["workflow_id"])
                if prepared_workflow_id != inner_workflow_id:
                    raise ResearchTaskCoordinatorActionError(
                        "Inner Explicit Claim workflow identity drifted"
                    )
                context = self._explicit_claim_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=inner_workflow_id,
                    artifact_type="explicit_claim_context",
                )
                context_artifact = asdict(
                    self._explicit_claim_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=inner_workflow_id,
                        artifact_type="explicit_claim_context",
                        payload=context,
                    )
                )
                snapshot = self._relevance_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=str(result["relevance_workflow_id"]),
                    artifact_type="abstract_snapshot",
                )
                managed_entry = build_managed_explicit_claim_entry(
                    task_id=task_id,
                    source_control_revision=source_head.control_revision,
                    control_session_id=state.session.control_session_id,
                    control_head_event_id=source_head.event_id,
                    control_head_event_sha256=control_event_sha256(source_head),
                    relevance_entry_bundle=relevance_entry_bundle,
                    relevance_result_bundle=result_bundle,
                    relevance_result_decision_bundle=result_decision_bundle,
                    inner_context=context,
                    inner_context_artifact=context_artifact,
                    abstract_snapshot=snapshot,
                )
                managed_bundle = self._explicit_claim_entries.persist(managed_entry)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="managed_explicit_claim_entry",
                    child_result_id=str(managed_entry["explicit_claim_entry_id"]),
                    child_artifact=managed_bundle.artifact_index_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ExplicitClaimBindingError,
            ManagedExplicitClaimError,
            RelevanceResultBundleError,
            RelevanceResultDecisionError,
            RelevanceScreeningEntryStoreError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def decide_research_task_explicit_claim_model_access(
        self,
        *,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record separate claim-formulation disclosure authority, without a model call."""

        required = {
            "action",
            "researcher_id",
            "decision_reason",
            "confirmations",
            "model_plan",
        }
        if (
            set(researcher_decision) != required
            or not isinstance(researcher_decision.get("confirmations"), Mapping)
            or not isinstance(researcher_decision.get("model_plan"), Mapping)
        ):
            raise ResearchTaskCoordinatorActionError(
                "Explicit Claim model-access decision has invalid fields"
            )
        confirmations = researcher_decision["confirmations"]
        model_plan = researcher_decision["model_plan"]
        assert isinstance(confirmations, Mapping)
        assert isinstance(model_plan, Mapping)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                entry_binding = bindings.get(ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY)
                if entry_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim model access requires a bound entry"
                    )
                entry_bundle = self._explicit_claim_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                preview = build_explicit_claim_model_access_decision(
                    entry_bundle=entry_bundle,
                    action=str(researcher_decision["action"]),
                    researcher_id=str(researcher_decision["researcher_id"]),
                    decision_reason=str(researcher_decision["decision_reason"]),
                    confirmations={str(key): value for key, value in confirmations.items()},
                    model_plan={str(key): value for key, value in model_plan.items()},
                    decided_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = dict(preview)
                for field_name in (
                    "schema_version",
                    "explicit_claim_access_decision_id",
                    "decision_sha256",
                    "decided_at_utc",
                ):
                    action_payload.pop(field_name)
                existing_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_explicit_claim_model_access_decision(
                        entry_bundle=entry_bundle,
                        action=str(preview["action"]),
                        researcher_id=str(preview["researcher_id"]),
                        decision_reason=str(preview["decision_reason"]),
                        confirmations=dict(preview["confirmations"]),
                        model_plan=dict(preview["model_plan"]),
                        decided_at_utc=intent.occurred_at_utc,
                    )
                    existing = self._explicit_claim_access.load_decision(entry_bundle=entry_bundle)
                    if (
                        existing.decision != expected
                        or existing_binding.child_result_id
                        != expected["explicit_claim_access_decision_id"]
                        or existing_binding.child_artifact != existing.decision_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Explicit Claim access decision differs"
                        )
                    if expected["action"] == "APPROVE":
                        release = build_explicit_claim_execution_release(
                            entry_bundle=entry_bundle,
                            decision_bundle=existing,
                            source_control_revision=intent.control_revision,
                            source_control_event_sha256=control_event_sha256(intent),
                        )
                        self._explicit_claim_access.persist_release(
                            entry_bundle=entry_bundle,
                            decision_bundle=existing,
                            release=release,
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "8.0.0"
                    or pending.action_type is not ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                entry = entry_bundle.entry
                intent = transaction.append_action_intent(
                    action_type=ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS),
                    execution_mode="EXPLICIT_CLAIM_RUNTIME",
                    explicit_claim_entry_id=str(entry["explicit_claim_entry_id"]),
                    explicit_claim_inner_workflow_id=str(entry["inner_explicit_claim_workflow_id"]),
                )
                decision = build_explicit_claim_model_access_decision(
                    entry_bundle=entry_bundle,
                    action=str(preview["action"]),
                    researcher_id=str(preview["researcher_id"]),
                    decision_reason=str(preview["decision_reason"]),
                    confirmations=dict(preview["confirmations"]),
                    model_plan=dict(preview["model_plan"]),
                    decided_at_utc=intent.occurred_at_utc,
                )
                decision_bundle = self._explicit_claim_access.persist_decision(
                    entry_bundle=entry_bundle,
                    decision=decision,
                )
                if decision["action"] == "APPROVE":
                    release = build_explicit_claim_execution_release(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        source_control_revision=intent.control_revision,
                        source_control_event_sha256=control_event_sha256(intent),
                    )
                    self._explicit_claim_access.persist_release(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release=release,
                    )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="explicit_claim_model_access_decision",
                    child_result_id=str(decision["explicit_claim_access_decision_id"]),
                    child_artifact=decision_bundle.decision_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ExplicitClaimAccessError,
            ManagedExplicitClaimError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def cancel_research_task_explicit_claim_model_access(
        self,
        *,
        task_id: str,
        cancellation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Cancel an approved two-leg release before either leg is consumed."""

        required = {
            "researcher_id",
            "cancellation_reason",
            "confirmation",
        }
        if set(cancellation) != required or not isinstance(
            cancellation.get("confirmation"), Mapping
        ):
            raise ResearchTaskCoordinatorActionError(
                "Explicit Claim cancellation has invalid fields"
            )
        confirmation = cancellation["confirmation"]
        assert isinstance(confirmation, Mapping)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL in bindings:
                    raise ResearchTaskCoordinatorActionError(
                        "Consumed Explicit Claim Proposal leg cannot be cancelled"
                    )
                entry_binding = bindings.get(ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim cancellation requires approved access"
                    )
                entry_bundle = self._explicit_claim_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                decision_bundle = self._explicit_claim_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_explicit_claim_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._explicit_claim_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["explicit_claim_execution_release_id"]),
                )
                preview = build_explicit_claim_model_access_cancellation(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    researcher_id=str(cancellation["researcher_id"]),
                    cancellation_reason=str(cancellation["cancellation_reason"]),
                    confirmation={str(key): value for key, value in confirmation.items()},
                    cancelled_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = dict(preview)
                for field_name in (
                    "schema_version",
                    "explicit_claim_access_cancellation_id",
                    "cancellation_sha256",
                    "cancelled_at_utc",
                ):
                    action_payload.pop(field_name)
                existing_binding = bindings.get(ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_explicit_claim_model_access_cancellation(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release_bundle=release_bundle,
                        researcher_id=str(preview["researcher_id"]),
                        cancellation_reason=str(preview["cancellation_reason"]),
                        confirmation=dict(preview["confirmation"]),
                        cancelled_at_utc=intent.occurred_at_utc,
                    )
                    stored = self._explicit_claim_access.load_cancellation(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release_bundle=release_bundle,
                    )
                    if (
                        stored.cancellation != expected
                        or existing_binding.child_result_id
                        != expected["explicit_claim_access_cancellation_id"]
                        or existing_binding.child_artifact != stored.cancellation_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Explicit Claim cancellation differs"
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "8.0.0"
                    or pending.action_type is not ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                entry = entry_bundle.entry
                intent = transaction.append_action_intent(
                    action_type=ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=(ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS),
                    execution_mode="EXPLICIT_CLAIM_RUNTIME",
                    explicit_claim_entry_id=str(entry["explicit_claim_entry_id"]),
                    explicit_claim_access_decision_id=str(
                        decision_bundle.decision["explicit_claim_access_decision_id"]
                    ),
                    explicit_claim_execution_release_sha256=str(
                        release["explicit_claim_execution_release_sha256"]
                    ),
                    explicit_claim_inner_workflow_id=str(entry["inner_explicit_claim_workflow_id"]),
                )
                record = build_explicit_claim_model_access_cancellation(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    researcher_id=str(preview["researcher_id"]),
                    cancellation_reason=str(preview["cancellation_reason"]),
                    confirmation=dict(preview["confirmation"]),
                    cancelled_at_utc=intent.occurred_at_utc,
                )
                stored = self._explicit_claim_access.persist_cancellation(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    cancellation=record,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="explicit_claim_model_access_cancellation",
                    child_result_id=str(record["explicit_claim_access_cancellation_id"]),
                    child_artifact=stored.cancellation_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ExplicitClaimAccessError,
            ManagedExplicitClaimError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_explicit_claim_proposal_action(
        self,
        *,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare the exact Proposal Host request and consume only that leg."""

        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS in bindings:
                    raise ResearchTaskCoordinatorActionError(
                        "Cancelled Explicit Claim access cannot prepare a Proposal"
                    )
                if ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL in bindings:
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "8.0.0"
                    or pending.action_type is not ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                entry_binding = bindings.get(ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim Proposal requires approved model access"
                    )
                entry_bundle = self._explicit_claim_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                decision_bundle = self._explicit_claim_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision = decision_bundle.decision
                if decision["action"] != "APPROVE":
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim Proposal lacks access approval"
                    )
                allowed_executors = tuple(
                    item["executor_identity_sha256"]
                    for item in decision["model_plan"]["ExplicitClaimProposal"]
                )
                if executor_identity not in allowed_executors:
                    raise ResearchTaskCoordinatorActionError(
                        "EXPLICIT_CLAIM_STAGE_EXECUTOR_NOT_APPROVED"
                    )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_explicit_claim_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._explicit_claim_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["explicit_claim_execution_release_id"]),
                )
                context = self._explicit_claim_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=str(entry["inner_explicit_claim_workflow_id"]),
                    artifact_type="explicit_claim_context",
                )
                prepared = self._explicit_claim_workflow.prepare(
                    task_id=task_id,
                    relevance_workflow_id=str(entry["inner_relevance_workflow_id"]),
                    relevance_screening_id=str(entry["inner_relevance_screening_id"]),
                    attempt_label=str(context["attempt_label"]),
                )
                context_packet = dict(prepared["model_request"])
                context_payload_sha256 = _payload_sha256(context_packet)
                attempt_id = (
                    "explicit_claim_attempt_"
                    + _payload_sha256(
                        {
                            "task_id": task_id,
                            "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
                            "explicit_claim_access_decision_id": decision[
                                "explicit_claim_access_decision_id"
                            ],
                            "explicit_claim_execution_release_sha256": release[
                                "explicit_claim_execution_release_sha256"
                            ],
                            "inner_explicit_claim_workflow_id": entry[
                                "inner_explicit_claim_workflow_id"
                            ],
                            "model_plan_sha256": decision["model_plan_sha256"],
                        }
                    )[:16]
                )
                identity_options = {
                    "execution_mode": "EXPLICIT_CLAIM_RUNTIME",
                    "model_executor_identity_sha256": executor_identity,
                    "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
                    "explicit_claim_access_decision_id": decision[
                        "explicit_claim_access_decision_id"
                    ],
                    "explicit_claim_attempt_id": attempt_id,
                    "explicit_claim_execution_release_sha256": release[
                        "explicit_claim_execution_release_sha256"
                    ],
                    "explicit_claim_inner_workflow_id": entry["inner_explicit_claim_workflow_id"],
                }
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    payload_sha256=context_payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    **identity_options,
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                request = build_explicit_claim_model_action_request(
                    task_id=task_id,
                    control_session_id=state.session.control_session_id,
                    action_type=ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=context_payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    action_predecessor_artifact=release_bundle.release_artifact,
                    registry_identities={
                        "managed_explicit_claim_contract": entry["managed_contract_sha256"]
                    },
                    preexisting_result_ids=(),
                    model_executor_identity_sha256=executor_identity,
                    explicit_claim_entry_id=entry["explicit_claim_entry_id"],
                    explicit_claim_entry_artifact=entry_bundle.entry_artifact,
                    explicit_claim_access_decision_id=decision["explicit_claim_access_decision_id"],
                    explicit_claim_access_decision_artifact=(decision_bundle.decision_artifact),
                    explicit_claim_execution_release_sha256=release[
                        "explicit_claim_execution_release_sha256"
                    ],
                    explicit_claim_execution_release_artifact=(release_bundle.release_artifact),
                    inner_explicit_claim_workflow_id=entry["inner_explicit_claim_workflow_id"],
                    managed_contract_sha256=entry["managed_contract_sha256"],
                    release_stage_leg_sha256=_payload_sha256(
                        release["stage_legs"]["ExplicitClaimProposal"]
                    ),
                    approved_stage_executor_identities=allowed_executors,
                    model_plan_sha256=decision["model_plan_sha256"],
                    independent_review_minimum=decision["independent_review_minimum"],
                    external_data_artifact=entry["source_artifacts"]["abstract_snapshot"],
                    explicit_claim_proposal_artifact=None,
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    payload_sha256=context_payload_sha256,
                    expected_action=ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    model_action_request_artifact=request_artifact,
                    **identity_options,
                )
                return {
                    "schema_version": "0.4.0",
                    "status": "EXPLICIT_CLAIM_PROPOSAL_MODEL_RESULT_REQUIRED",
                    "task_id": task_id,
                    "control_revision": transaction.state().control_revision,
                    "action_type": intent.action_type.value,
                    "action_key_sha256": intent.action_key_sha256,
                    "child_attempt_label": intent.child_attempt_label,
                    "explicit_claim_attempt_id": attempt_id,
                    "model_action_request": request,
                    "model_action_request_artifact": request_artifact,
                    "context_packet": context_packet,
                    "expected_stage_names": list(request["expected_stage_names"]),
                    "proposal_release_leg_consumed": True,
                    "review_release_leg_consumed": False,
                    "no_network": True,
                    "instructions": (
                        "Run only ExplicitClaimProposal with the approved executor, "
                        "then return its exact structured output for local validation."
                    ),
                }
        except (
            ExplicitClaimAccessError,
            ExplicitClaimBindingError,
            ExplicitClaimFailureTerminalError,
            ManagedExplicitClaimError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_explicit_claim_proposal_result(
        self,
        *,
        task_id: str,
        proposal_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt one exact Proposal and bind its deterministic inner check."""

        proposal = dict(proposal_output)
        try:
            normalized_host = normalize_relevance_host_assertion(
                host_assertion,
                expected_stage_name="ExplicitClaimProposal",
            )
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                existing_binding = bindings.get(ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL)
                if existing_binding is not None:
                    stored = self._explicit_claim_bundles.load_proposal(
                        task_id=task_id,
                        bundle_id=str(existing_binding.child_result_id),
                    )
                    persisted = self._explicit_claim_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=str(stored.bundle["inner_explicit_claim_workflow_id"]),
                        artifact_type="explicit_claim_proposal",
                    )
                    if (
                        persisted != proposal
                        or stored.bundle["proposal_host_assertion"] != normalized_host
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Explicit Claim Proposal differs from replay"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "8.0.0"
                    or intent.action_type is not ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "No exact Explicit Claim Proposal awaits a result"
                    )
                request, request_artifact = self._load_explicit_claim_host_request(
                    state=state,
                    intent=intent,
                )
                entry_binding = bindings.get(ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim Proposal lacks exact predecessors"
                    )
                entry_bundle = self._explicit_claim_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                decision_bundle = self._explicit_claim_access.load_decision(
                    entry_bundle=entry_bundle
                )
                _assert_explicit_claim_host_adoption_authority(
                    assertion=normalized_host,
                    request=request,
                    decision=decision_bundle.decision,
                    stage_name="ExplicitClaimProposal",
                    model_output=proposal,
                )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_explicit_claim_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._explicit_claim_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["explicit_claim_execution_release_id"]),
                )
                advanced = self._explicit_claim_workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(entry_bundle.entry["inner_explicit_claim_workflow_id"]),
                    explicit_claim_proposal=proposal,
                )
                if advanced.get("status") != ("EXPLICIT_CLAIM_INDEPENDENT_REVIEW_REQUIRED"):
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim Proposal did not pass its local check"
                    )
                workflow_id = str(entry_bundle.entry["inner_explicit_claim_workflow_id"])
                persisted = self._explicit_claim_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="explicit_claim_proposal",
                )
                check = self._explicit_claim_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="explicit_claim_check",
                )
                if persisted != proposal:
                    raise ResearchTaskCoordinatorActionError(
                        "Persisted Explicit Claim Proposal differs from Host output"
                    )
                proposal_artifact = asdict(
                    self._explicit_claim_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        artifact_type="explicit_claim_proposal",
                        payload=persisted,
                    )
                )
                check_artifact = asdict(
                    self._explicit_claim_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        artifact_type="explicit_claim_check",
                        payload=check,
                    )
                )
                bundle = build_managed_explicit_claim_proposal_bundle(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    proposal=persisted,
                    proposal_artifact=proposal_artifact,
                    deterministic_check=check,
                    deterministic_check_artifact=check_artifact,
                    host_assertion=normalized_host,
                )
                stored = self._explicit_claim_bundles.persist_proposal(bundle)
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type="managed_explicit_claim_proposal_bundle",
                    child_result_id=str(bundle["explicit_claim_proposal_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    stage_receipts=(
                        {
                            **normalized_host,
                            "source_payload_sha256": request["context_payload_sha256"],
                            "predecessor_result_sha256": None,
                            "structured_result_sha256": (stored.artifact_index_artifact["sha256"]),
                        },
                    ),
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="managed_explicit_claim_proposal_bundle",
                    child_result_id=str(bundle["explicit_claim_proposal_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ExplicitClaimAccessError,
            ExplicitClaimBindingError,
            ExplicitClaimFailureTerminalError,
            ManagedExplicitClaimError,
            ManagedExplicitClaimResultError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_explicit_claim_formulation_review_action(
        self,
        *,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare the exact independent review request after Proposal binding."""

        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW in bindings:
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "8.0.0"
                    or pending.action_type
                    is not ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                entry_binding = bindings.get(ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS)
                proposal_binding = bindings.get(ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL)
                if (
                    entry_binding is None
                    or decision_binding is None
                    or proposal_binding is None
                    or proposal_binding.child_result_type
                    != "managed_explicit_claim_proposal_bundle"
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim review requires a bound Proposal"
                    )
                entry_bundle = self._explicit_claim_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                decision_bundle = self._explicit_claim_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision = decision_bundle.decision
                allowed_executors = tuple(
                    item["executor_identity_sha256"]
                    for item in decision["model_plan"]["ExplicitClaimFormulationReview"]
                )
                if executor_identity not in allowed_executors:
                    raise ResearchTaskCoordinatorActionError(
                        "EXPLICIT_CLAIM_STAGE_EXECUTOR_NOT_APPROVED"
                    )
                proposal_bundle = self._explicit_claim_bundles.load_proposal(
                    task_id=task_id,
                    bundle_id=str(proposal_binding.child_result_id),
                )
                if proposal_binding.child_artifact != (proposal_bundle.artifact_index_artifact):
                    raise ResearchTaskCoordinatorActionError(
                        "Bound Explicit Claim Proposal Artifact drifted"
                    )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_explicit_claim_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._explicit_claim_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["explicit_claim_execution_release_id"]),
                )
                advanced = self._explicit_claim_workflow.prepare_review_request(
                    task_id=task_id,
                    workflow_id=str(entry["inner_explicit_claim_workflow_id"]),
                )
                context_packet = dict(advanced["model_request"])
                context_payload_sha256 = _payload_sha256(context_packet)
                attempt_id = str(proposal_bundle.bundle["explicit_claim_attempt_id"])
                identity_options = {
                    "execution_mode": "EXPLICIT_CLAIM_RUNTIME",
                    "model_executor_identity_sha256": executor_identity,
                    "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
                    "explicit_claim_access_decision_id": decision[
                        "explicit_claim_access_decision_id"
                    ],
                    "explicit_claim_attempt_id": attempt_id,
                    "explicit_claim_execution_release_sha256": release[
                        "explicit_claim_execution_release_sha256"
                    ],
                    "explicit_claim_inner_workflow_id": entry["inner_explicit_claim_workflow_id"],
                    "explicit_claim_proposal_bundle_id": proposal_bundle.bundle[
                        "explicit_claim_proposal_bundle_id"
                    ],
                }
                action_key, attempt_label = self._control.action_identity(
                    state=state,
                    action_type=(ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW),
                    payload_sha256=context_payload_sha256,
                    provider_config_identity_sha256=None,
                    decision_recorded_at_utc=None,
                    **identity_options,
                )
                session_artifact = state.events[0].session_artifact
                if session_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Control session event omitted its Artifact"
                    )
                proposal_artifact = proposal_bundle.artifact_index_artifact
                review_leg_binding = {
                    "stage_leg": release["stage_legs"]["ExplicitClaimFormulationReview"],
                    "explicit_claim_proposal_artifact_sha256": proposal_artifact["sha256"],
                }
                request = build_explicit_claim_model_action_request(
                    task_id=task_id,
                    control_session_id=state.session.control_session_id,
                    action_type=(ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW),
                    action_key_sha256=action_key,
                    child_attempt_label=attempt_label,
                    context_payload_sha256=context_payload_sha256,
                    control_session_artifact=session_artifact,
                    control_session_request_sha256=state.session.request_sha256,
                    action_predecessor_artifact=proposal_artifact,
                    registry_identities={
                        "managed_explicit_claim_contract": entry["managed_contract_sha256"]
                    },
                    preexisting_result_ids=(
                        str(proposal_bundle.bundle["explicit_claim_proposal_bundle_id"]),
                    ),
                    model_executor_identity_sha256=executor_identity,
                    explicit_claim_entry_id=entry["explicit_claim_entry_id"],
                    explicit_claim_entry_artifact=entry_bundle.entry_artifact,
                    explicit_claim_access_decision_id=decision["explicit_claim_access_decision_id"],
                    explicit_claim_access_decision_artifact=(decision_bundle.decision_artifact),
                    explicit_claim_execution_release_sha256=release[
                        "explicit_claim_execution_release_sha256"
                    ],
                    explicit_claim_execution_release_artifact=(release_bundle.release_artifact),
                    inner_explicit_claim_workflow_id=entry["inner_explicit_claim_workflow_id"],
                    managed_contract_sha256=entry["managed_contract_sha256"],
                    release_stage_leg_sha256=_payload_sha256(review_leg_binding),
                    approved_stage_executor_identities=allowed_executors,
                    model_plan_sha256=decision["model_plan_sha256"],
                    independent_review_minimum=decision["independent_review_minimum"],
                    external_data_artifact=entry["source_artifacts"]["abstract_snapshot"],
                    explicit_claim_proposal_artifact=proposal_artifact,
                )
                request_artifact = self._model_actions.persist_request(request)
                intent = transaction.append_action_intent(
                    action_type=(ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW),
                    payload_sha256=context_payload_sha256,
                    expected_action=(ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW),
                    model_action_request_artifact=request_artifact,
                    **identity_options,
                )
                return {
                    "schema_version": "0.4.0",
                    "status": ("EXPLICIT_CLAIM_FORMULATION_REVIEW_MODEL_RESULT_REQUIRED"),
                    "task_id": task_id,
                    "control_revision": transaction.state().control_revision,
                    "action_type": intent.action_type.value,
                    "action_key_sha256": intent.action_key_sha256,
                    "child_attempt_label": intent.child_attempt_label,
                    "explicit_claim_attempt_id": attempt_id,
                    "model_action_request": request,
                    "model_action_request_artifact": request_artifact,
                    "context_packet": context_packet,
                    "expected_stage_names": list(request["expected_stage_names"]),
                    "proposal_release_leg_consumed": True,
                    "review_release_leg_consumed": True,
                    "no_network": True,
                    "instructions": (
                        "Run only ExplicitClaimFormulationReview in a distinct "
                        "session and return the exact structured result."
                    ),
                }
        except (
            ExplicitClaimAccessError,
            ExplicitClaimBindingError,
            ManagedExplicitClaimError,
            ManagedExplicitClaimResultError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_explicit_claim_formulation_review_result(
        self,
        *,
        task_id: str,
        review_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt the exact independent review and bind a closed M4j result."""

        review = dict(review_output)
        try:
            normalized_host = normalize_relevance_host_assertion(
                host_assertion,
                expected_stage_name="ExplicitClaimFormulationReview",
            )
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                existing_binding = bindings.get(
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
                )
                if existing_binding is not None:
                    stored = self._explicit_claim_bundles.load_result(
                        task_id=task_id,
                        bundle_id=str(existing_binding.child_result_id),
                    )
                    persisted = self._explicit_claim_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=str(stored.bundle["inner_explicit_claim_workflow_id"]),
                        artifact_type="explicit_claim_review",
                    )
                    if (
                        persisted != review
                        or stored.bundle["review_host_assertion"] != normalized_host
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Explicit Claim review differs from replay"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "8.0.0"
                    or intent.action_type
                    is not ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "No exact Explicit Claim review awaits a result"
                    )
                request, request_artifact = self._load_explicit_claim_host_request(
                    state=state,
                    intent=intent,
                )
                entry_binding = bindings.get(ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS)
                proposal_binding = bindings.get(ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL)
                if entry_binding is None or decision_binding is None or proposal_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim review lacks exact predecessors"
                    )
                entry_bundle = self._explicit_claim_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                decision_bundle = self._explicit_claim_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_explicit_claim_execution_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._explicit_claim_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["explicit_claim_execution_release_id"]),
                )
                proposal_bundle = self._explicit_claim_bundles.load_proposal(
                    task_id=task_id,
                    bundle_id=str(proposal_binding.child_result_id),
                )
                if (
                    proposal_binding.child_artifact != proposal_bundle.artifact_index_artifact
                    or intent.explicit_claim_proposal_bundle_id
                    != proposal_bundle.bundle["explicit_claim_proposal_bundle_id"]
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim review Proposal predecessor drifted"
                    )
                _assert_explicit_claim_host_adoption_authority(
                    assertion=normalized_host,
                    request=request,
                    decision=decision_bundle.decision,
                    stage_name="ExplicitClaimFormulationReview",
                    model_output=review,
                    predecessor_host_assertion=proposal_bundle.bundle["proposal_host_assertion"],
                )
                advanced = self._explicit_claim_workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(entry_bundle.entry["inner_explicit_claim_workflow_id"]),
                    explicit_claim_review=review,
                )
                if advanced.get("status") not in {"APPROVED", "BLOCKED"}:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim review did not produce a terminal manifest"
                    )
                workflow_id = str(entry_bundle.entry["inner_explicit_claim_workflow_id"])
                persisted_review = self._explicit_claim_workflow_store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="explicit_claim_review",
                )
                if persisted_review != review:
                    raise ResearchTaskCoordinatorActionError(
                        "Persisted Explicit Claim review differs from Host output"
                    )
                review_artifact = asdict(
                    self._explicit_claim_workflow_store.write_stage(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        artifact_type="explicit_claim_review",
                        payload=persisted_review,
                    )
                )
                manifest = dict(advanced["explicit_claim_binding_manifest"])
                manifest_artifact = asdict(
                    self._explicit_claim_workflow_store.persist_manifest(manifest)
                )
                manifest_index_path = self._runs_root / str(
                    manifest["artifact_index_relative_path"]
                )
                manifest_index_artifact = asdict(
                    self._explicit_claim_workflow_store.reference(
                        manifest_index_path,
                        artifact_type="explicit_claim_binding_artifact_index",
                    )
                )
                proposal_intent = self._source_intent(state, proposal_binding)
                proposal_request, proposal_request_artifact = (
                    self._load_explicit_claim_host_request(
                        state=state,
                        intent=proposal_intent,
                    )
                )
                proposal_receipt_artifact = proposal_binding.model_action_receipt_artifact
                if proposal_receipt_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim Proposal omitted its Host receipt"
                    )
                proposal_receipt_payload = self._control.verify_child_artifact(
                    task_id=task_id,
                    artifact=proposal_receipt_artifact,
                )
                proposal_receipt, authoritative_receipt_artifact = self._model_actions.load_receipt(
                    task_id=task_id,
                    model_action_receipt_id=str(
                        proposal_receipt_payload.get("model_action_receipt_id", "")
                    ),
                )
                expected_proposal_receipt = build_model_action_receipt(
                    request=proposal_request,
                    request_artifact=proposal_request_artifact,
                    source_action_intent=proposal_intent,
                    child_result_type="managed_explicit_claim_proposal_bundle",
                    child_result_id=str(
                        proposal_bundle.bundle["explicit_claim_proposal_bundle_id"]
                    ),
                    child_artifact=proposal_bundle.artifact_index_artifact,
                    stage_receipts=proposal_receipt["stage_receipts"],
                )
                if (
                    proposal_receipt != proposal_receipt_payload
                    or authoritative_receipt_artifact != proposal_receipt_artifact
                    or expected_proposal_receipt != proposal_receipt
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim Proposal receipt drifted"
                    )
                independence = derive_model_independence_assurance(
                    predecessor=proposal_bundle.bundle["proposal_host_assertion"],
                    reviewer=normalized_host,
                )
                reported_independence = (
                    "SAME_EXECUTOR_DIFFERENT_ASSERTED_SESSION"
                    if request["model_executor_identity_sha256"]
                    == proposal_bundle.bundle["proposal_executor_identity_sha256"]
                    else independence
                )
                result = build_managed_explicit_claim_result_bundle(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    proposal_bundle=proposal_bundle,
                    proposal_request_artifact=proposal_request_artifact,
                    proposal_receipt_artifact=proposal_receipt_artifact,
                    review_request=request,
                    review_request_artifact=request_artifact,
                    review_intent=intent,
                    review=persisted_review,
                    review_artifact=review_artifact,
                    inner_manifest=manifest,
                    inner_manifest_artifact=manifest_artifact,
                    inner_manifest_index_artifact=manifest_index_artifact,
                    review_host_assertion=normalized_host,
                    actual_independence_assurance=reported_independence,
                )
                stored = self._explicit_claim_bundles.persist_result(result)
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type="managed_explicit_claim_result_bundle",
                    child_result_id=str(result["explicit_claim_result_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    stage_receipts=(
                        {
                            **normalized_host,
                            "source_payload_sha256": request["context_payload_sha256"],
                            "predecessor_result_sha256": None,
                            "structured_result_sha256": (stored.artifact_index_artifact["sha256"]),
                            "independence_assurance": reported_independence,
                        },
                    ),
                    independence_predecessor=proposal_bundle.bundle["proposal_host_assertion"],
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="managed_explicit_claim_result_bundle",
                    child_result_id=str(result["explicit_claim_result_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ExplicitClaimAccessError,
            ExplicitClaimBindingError,
            ManagedExplicitClaimError,
            ManagedExplicitClaimResultError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def decide_research_task_explicit_claim_result(
        self,
        *,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Accept an exact ordered claim subset, without executing Direction."""

        required = {
            "action",
            "accepted_for_direction_preparation",
            "researcher_id",
            "decision_reason",
            "confirmations",
        }
        if (
            set(researcher_decision) != required
            or not isinstance(
                researcher_decision.get("accepted_for_direction_preparation"),
                (list, tuple),
            )
            or not isinstance(researcher_decision.get("confirmations"), Mapping)
        ):
            raise ResearchTaskCoordinatorActionError(
                "Explicit Claim result decision has invalid fields"
            )
        accepted = researcher_decision["accepted_for_direction_preparation"]
        confirmations = researcher_decision["confirmations"]
        assert isinstance(accepted, (list, tuple))
        assert isinstance(confirmations, Mapping)
        try:
            with self._control.transaction(task_id) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                result_binding = bindings.get(
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
                )
                if (
                    result_binding is None
                    or result_binding.child_result_type != "managed_explicit_claim_result_bundle"
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim decision requires a bound reviewed result"
                    )
                result_bundle = self._explicit_claim_bundles.load_result(
                    task_id=task_id,
                    bundle_id=str(result_binding.child_result_id),
                )
                preview = build_explicit_claim_result_researcher_decision(
                    result_bundle=result_bundle,
                    action=str(researcher_decision["action"]),
                    accepted_for_direction_preparation=[str(item) for item in accepted],
                    researcher_id=str(researcher_decision["researcher_id"]),
                    decision_reason=str(researcher_decision["decision_reason"]),
                    confirmations={str(key): value for key, value in confirmations.items()},
                    decided_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = dict(preview)
                for field_name in (
                    "schema_version",
                    "explicit_claim_result_decision_id",
                    "decision_sha256",
                    "decided_at_utc",
                ):
                    action_payload.pop(field_name)
                existing_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_explicit_claim_result_researcher_decision(
                        result_bundle=result_bundle,
                        action=str(preview["action"]),
                        accepted_for_direction_preparation=list(
                            preview["accepted_for_direction_preparation"]
                        ),
                        researcher_id=str(preview["researcher_id"]),
                        decision_reason=str(preview["decision_reason"]),
                        confirmations=dict(preview["confirmations"]),
                        decided_at_utc=intent.occurred_at_utc,
                    )
                    stored = self._explicit_claim_bundles.load_decision(
                        result_bundle=result_bundle,
                        decision_id=str(existing_binding.child_result_id),
                    )
                    if (
                        stored.decision != expected
                        or existing_binding.child_artifact != stored.decision_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Explicit Claim result decision differs"
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "8.0.0"
                    or pending.action_type is not ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                result = result_bundle.bundle
                intent = transaction.append_action_intent(
                    action_type=ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT,
                    execution_mode="EXPLICIT_CLAIM_RUNTIME",
                    explicit_claim_entry_id=str(result["explicit_claim_entry_id"]),
                    explicit_claim_access_decision_id=str(
                        result["explicit_claim_access_decision_id"]
                    ),
                    explicit_claim_attempt_id=str(result["explicit_claim_attempt_id"]),
                    explicit_claim_execution_release_sha256=str(
                        result["explicit_claim_execution_release_sha256"]
                    ),
                    explicit_claim_inner_workflow_id=str(
                        result["inner_explicit_claim_workflow_id"]
                    ),
                    explicit_claim_proposal_bundle_id=str(
                        result["explicit_claim_proposal_bundle_id"]
                    ),
                    explicit_claim_result_bundle_id=str(result["explicit_claim_result_bundle_id"]),
                )
                decision = build_explicit_claim_result_researcher_decision(
                    result_bundle=result_bundle,
                    action=str(preview["action"]),
                    accepted_for_direction_preparation=list(
                        preview["accepted_for_direction_preparation"]
                    ),
                    researcher_id=str(preview["researcher_id"]),
                    decision_reason=str(preview["decision_reason"]),
                    confirmations=dict(preview["confirmations"]),
                    decided_at_utc=intent.occurred_at_utc,
                )
                stored = self._explicit_claim_bundles.persist_decision(
                    result_bundle=result_bundle,
                    decision=decision,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="explicit_claim_result_researcher_decision",
                    child_result_id=str(decision["explicit_claim_result_decision_id"]),
                    child_artifact=stored.decision_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ManagedExplicitClaimResultError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_claim_direction_entry(
        self,
        *,
        task_id: str,
    ) -> dict[str, Any]:
        """Bind one accepted M4j claim subset to an offline M4k entry."""

        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                existing_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
                if existing_binding is not None:
                    stored = self._claim_direction_entries.load(
                        task_id=task_id,
                        entry_id=str(existing_binding.child_result_id),
                    )
                    if (
                        existing_binding.child_result_type != "managed_claim_direction_entry"
                        or existing_binding.child_artifact != stored.artifact_index_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Bound Claim Direction entry drifted"
                        )
                    return self._project_state(state)

                result_binding = bindings.get(
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
                )
                decision_binding = bindings.get(ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT)
                if result_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction entry requires an accepted M4j result"
                    )
                result_bundle = self._explicit_claim_bundles.load_result(
                    task_id=task_id,
                    bundle_id=str(result_binding.child_result_id),
                )
                decision_bundle = self._explicit_claim_bundles.load_decision(
                    result_bundle=result_bundle,
                    decision_id=str(decision_binding.child_result_id),
                )
                result = result_bundle.bundle
                decision = decision_bundle.decision
                if (
                    result_binding.child_result_type != "managed_explicit_claim_result_bundle"
                    or result_binding.child_artifact != result_bundle.artifact_index_artifact
                    or decision_binding.child_result_type
                    != "explicit_claim_result_researcher_decision"
                    or decision_binding.child_artifact != decision_bundle.decision_artifact
                    or decision["action"] != "ACCEPT"
                    or decision["can_prepare_claim_direction_entry"] is not True
                    or decision["can_execute_claim_direction"] is not False
                    or decision["can_enter_claim_ledger"] is not False
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction entry source is not the exact accepted M4j result"
                    )
                accepted = [str(item) for item in decision["accepted_for_direction_preparation"]]
                approved_by_id = {
                    str(item["claim_id"]): dict(item) for item in result["approved_claim_index"]
                }
                if (
                    not accepted
                    or len(accepted) != len(set(accepted))
                    or any(claim_id not in approved_by_id for claim_id in accepted)
                ):
                    raise ResearchTaskCoordinatorActionError("Accepted M4j claim subset is invalid")
                contexts = [
                    self._claim_direction_workflow.build_context(
                        task_id=task_id,
                        claim_binding_workflow_id=str(result["inner_explicit_claim_workflow_id"]),
                        claim_binding_id=str(result["inner_claim_binding_id"]),
                        claim_id=claim_id,
                    )
                    for claim_id in accepted
                ]
                workflow_ids = [context.workflow_id for context in contexts]
                workflow_ids_sha256 = hashlib.sha256(
                    canonical_json_bytes(
                        workflow_ids,
                        error_type=ResearchTaskCoordinatorActionError,
                        error_message=("Claim Direction workflow IDs are not canonical JSON"),
                    )
                ).hexdigest()
                batch_digest = claim_direction_batch_digest(
                    approved_claims=[approved_by_id[item] for item in accepted],
                    contexts=contexts,
                )
                current_inventory = inspect_claim_direction_inner_state(
                    runs_root=self._runs_root,
                    contexts=contexts,
                )
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "9.0.0"
                    or pending.action_type is not ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY
                    or pending.claim_direction_inner_workflow_ids_sha256 != workflow_ids_sha256
                    or pending.claim_direction_batch_digest != batch_digest
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                source_events = state.events[:-1] if pending is not None else state.events
                source_head = source_events[-1]
                if (
                    source_head.event_id != decision_binding.event_id
                    or source_head.event_kind is not ControlEventKind.ACTION_BINDING
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction entry requires the accepted M4j decision at control head"
                    )
                action_payload = {
                    "schema_version": "0.1.0",
                    "task_id": task_id,
                    "control_session_id": state.session.control_session_id,
                    "source_control_revision": source_head.control_revision,
                    "source_control_event_id": source_head.event_id,
                    "source_control_event_sha256": control_event_sha256(source_head),
                    "explicit_claim_result_bundle_id": result["explicit_claim_result_bundle_id"],
                    "explicit_claim_result_decision_id": decision[
                        "explicit_claim_result_decision_id"
                    ],
                    "accepted_claim_ids": accepted,
                    "inner_direction_workflow_ids_sha256": workflow_ids_sha256,
                    "batch_digest": batch_digest,
                }
                intent = transaction.append_action_intent(
                    action_type=ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY,
                    execution_mode="CLAIM_DIRECTION_RUNTIME",
                    claim_direction_inner_workflow_ids_sha256=(workflow_ids_sha256),
                    claim_direction_batch_digest=batch_digest,
                )
                inventory_bundle = self._claim_direction_preparations.persist_or_load(
                    task_id=task_id,
                    explicit_claim_result_decision_id=str(
                        decision["explicit_claim_result_decision_id"]
                    ),
                    inventory_items=current_inventory,
                )
                verify_inventory_replay_progression(
                    frozen_inventory=inventory_bundle.inventory,
                    current_inventory_items=current_inventory,
                )
                context_artifacts: list[dict[str, Any]] = []
                for context in contexts:
                    prepared = self._claim_direction_workflow.persist_context(context)
                    if (
                        prepared["model_request"]["task_context"]["workflow_id"]
                        != context.workflow_id
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Inner Claim Direction workflow identity drifted"
                        )
                    context_artifacts.append(
                        asdict(
                            self._claim_direction_workflow_store.write_stage(
                                task_id=task_id,
                                workflow_id=context.workflow_id,
                                artifact_type="claim_direction_context",
                                payload=context.to_dict(),
                            )
                        )
                    )
                verify_inventory_replay_progression(
                    frozen_inventory=inventory_bundle.inventory,
                    current_inventory_items=inspect_claim_direction_inner_state(
                        runs_root=self._runs_root,
                        contexts=contexts,
                    ),
                )
                entry = build_managed_claim_direction_entry(
                    task_id=task_id,
                    source_control_revision=source_head.control_revision,
                    control_session_id=state.session.control_session_id,
                    control_head_event_id=source_head.event_id,
                    control_head_event_sha256=control_event_sha256(source_head),
                    explicit_claim_result_bundle=result_bundle,
                    explicit_claim_result_decision_bundle=decision_bundle,
                    contexts=contexts,
                    context_artifacts=context_artifacts,
                    prewrite_inventory_bundle=inventory_bundle,
                )
                if entry["batch_digest"] != batch_digest:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction batch identity drifted after persistence"
                    )
                stored = self._claim_direction_entries.persist(entry)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="managed_claim_direction_entry",
                    child_result_id=str(entry["claim_direction_entry_id"]),
                    child_artifact=stored.artifact_index_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ClaimDirectionScreeningError,
            ManagedClaimDirectionError,
            ManagedExplicitClaimResultError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def decide_research_task_claim_direction_model_access(
        self,
        *,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record exact M4k disclosure and bounded-cost authority; do not call a model."""

        legacy_required = {
            "action",
            "researcher_id",
            "decision_reason",
            "confirmations",
            "model_plan",
        }
        r1_required = legacy_required | {"host_runtime_contract_version"}
        if (
            frozenset(researcher_decision)
            not in {frozenset(legacy_required), frozenset(r1_required)}
            or not isinstance(researcher_decision.get("confirmations"), Mapping)
            or not isinstance(researcher_decision.get("model_plan"), Mapping)
        ):
            raise ResearchTaskCoordinatorActionError(
                "Claim Direction model-access decision has invalid fields"
            )
        confirmations = researcher_decision["confirmations"]
        model_plan = researcher_decision["model_plan"]
        assert isinstance(confirmations, Mapping)
        assert isinstance(model_plan, Mapping)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
                if entry_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction model access requires a bound entry"
                    )
                entry_bundle = self._claim_direction_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                if (
                    entry_binding.child_result_type != "managed_claim_direction_entry"
                    or entry_binding.child_artifact != entry_bundle.artifact_index_artifact
                ):
                    raise ResearchTaskCoordinatorActionError("Bound Claim Direction entry drifted")
                capacity = self._claim_direction_access.capacity_projection(
                    entry_bundle=entry_bundle
                )
                preview = build_claim_direction_model_access_decision(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    action=str(researcher_decision["action"]),
                    researcher_id=str(researcher_decision["researcher_id"]),
                    decision_reason=str(researcher_decision["decision_reason"]),
                    confirmations={str(key): value for key, value in confirmations.items()},
                    model_plan={str(key): value for key, value in model_plan.items()},
                    host_runtime_contract_version=researcher_decision.get(
                        "host_runtime_contract_version"
                    ),
                    decided_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = dict(preview)
                for field_name in (
                    "schema_version",
                    "claim_direction_access_decision_id",
                    "decision_sha256",
                    "decided_at_utc",
                ):
                    action_payload.pop(field_name)
                existing_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_claim_direction_model_access_decision(
                        entry_bundle=entry_bundle,
                        capacity_projection=capacity,
                        action=str(preview["action"]),
                        researcher_id=str(preview["researcher_id"]),
                        decision_reason=str(preview["decision_reason"]),
                        confirmations=dict(preview["confirmations"]),
                        model_plan=dict(preview["model_plan"]),
                        host_runtime_contract_version=preview.get("host_runtime_contract_version"),
                        decided_at_utc=intent.occurred_at_utc,
                    )
                    existing = self._claim_direction_access.load_decision(entry_bundle=entry_bundle)
                    if (
                        existing.decision != expected
                        or existing_binding.child_result_id
                        != expected["claim_direction_access_decision_id"]
                        or existing_binding.child_artifact != existing.decision_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Claim Direction access decision differs"
                        )
                    if expected["action"] == "APPROVE":
                        release = build_claim_direction_execution_release(
                            entry_bundle=entry_bundle,
                            capacity_projection=capacity,
                            decision_bundle=existing,
                            source_control_revision=intent.control_revision,
                            source_control_event_sha256=control_event_sha256(intent),
                        )
                        self._claim_direction_access.persist_release(
                            entry_bundle=entry_bundle,
                            decision_bundle=existing,
                            release=release,
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "9.0.0"
                    or pending.action_type is not ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                workflow_ids_sha256 = hashlib.sha256(
                    canonical_json_bytes(
                        entry["inner_direction_workflow_ids"],
                        error_type=ResearchTaskCoordinatorActionError,
                        error_message="Claim Direction workflow IDs are not canonical JSON",
                    )
                ).hexdigest()
                intent = transaction.append_action_intent(
                    action_type=ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS,
                    execution_mode="CLAIM_DIRECTION_RUNTIME",
                    claim_direction_entry_id=str(entry["claim_direction_entry_id"]),
                    claim_direction_inner_workflow_ids_sha256=workflow_ids_sha256,
                    claim_direction_batch_digest=str(entry["batch_digest"]),
                )
                decision = build_claim_direction_model_access_decision(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    action=str(preview["action"]),
                    researcher_id=str(preview["researcher_id"]),
                    decision_reason=str(preview["decision_reason"]),
                    confirmations=dict(preview["confirmations"]),
                    model_plan=dict(preview["model_plan"]),
                    host_runtime_contract_version=preview.get("host_runtime_contract_version"),
                    decided_at_utc=intent.occurred_at_utc,
                )
                decision_bundle = self._claim_direction_access.persist_decision(
                    entry_bundle=entry_bundle,
                    decision=decision,
                )
                if decision["action"] == "APPROVE":
                    release = build_claim_direction_execution_release(
                        entry_bundle=entry_bundle,
                        capacity_projection=capacity,
                        decision_bundle=decision_bundle,
                        source_control_revision=intent.control_revision,
                        source_control_event_sha256=control_event_sha256(intent),
                    )
                    self._claim_direction_access.persist_release(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release=release,
                    )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="claim_direction_model_access_decision",
                    child_result_id=str(decision["claim_direction_access_decision_id"]),
                    child_artifact=decision_bundle.decision_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ClaimDirectionAccessError,
            ManagedClaimDirectionError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def cancel_research_task_claim_direction_model_access(
        self,
        *,
        task_id: str,
        cancellation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Cancel an approved M4k release before any attempt starts."""

        required = {"researcher_id", "cancellation_reason", "confirmation"}
        if set(cancellation) != required or not isinstance(
            cancellation.get("confirmation"), Mapping
        ):
            raise ResearchTaskCoordinatorActionError(
                "Claim Direction cancellation has invalid fields"
            )
        confirmation = cancellation["confirmation"]
        assert isinstance(confirmation, Mapping)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL in bindings:
                    raise ResearchTaskCoordinatorActionError(
                        "Started Claim Direction Proposal leg cannot be cancelled"
                    )
                entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction cancellation requires approved access"
                    )
                entry_bundle = self._claim_direction_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                capacity = self._claim_direction_access.capacity_projection(
                    entry_bundle=entry_bundle
                )
                decision_bundle = self._claim_direction_access.load_decision(
                    entry_bundle=entry_bundle
                )
                if decision_bundle.decision["action"] != "APPROVE":
                    raise ResearchTaskCoordinatorActionError(
                        "Rejected Claim Direction access cannot be cancelled"
                    )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_claim_direction_execution_release(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._claim_direction_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["claim_direction_execution_release_id"]),
                )
                preview = build_claim_direction_model_access_cancellation(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    researcher_id=str(cancellation["researcher_id"]),
                    cancellation_reason=str(cancellation["cancellation_reason"]),
                    confirmation={str(key): value for key, value in confirmation.items()},
                    cancelled_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = dict(preview)
                for field_name in (
                    "schema_version",
                    "claim_direction_access_cancellation_id",
                    "cancellation_sha256",
                    "cancelled_at_utc",
                ):
                    action_payload.pop(field_name)
                existing_binding = bindings.get(ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_claim_direction_model_access_cancellation(
                        entry_bundle=entry_bundle,
                        capacity_projection=capacity,
                        decision_bundle=decision_bundle,
                        release_bundle=release_bundle,
                        researcher_id=str(preview["researcher_id"]),
                        cancellation_reason=str(preview["cancellation_reason"]),
                        confirmation=dict(preview["confirmation"]),
                        cancelled_at_utc=intent.occurred_at_utc,
                    )
                    stored = self._claim_direction_access.load_cancellation(
                        entry_bundle=entry_bundle,
                        decision_bundle=decision_bundle,
                        release_bundle=release_bundle,
                    )
                    if (
                        stored.cancellation != expected
                        or existing_binding.child_result_id
                        != expected["claim_direction_access_cancellation_id"]
                        or existing_binding.child_artifact != stored.cancellation_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Claim Direction cancellation differs"
                        )
                    return self._project_state(state)
                pending = state.pending_action_intent
                if pending is not None and (
                    pending.schema_version != "9.0.0"
                    or pending.action_type is not ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A different control action is already pending"
                    )
                workflow_ids_sha256 = hashlib.sha256(
                    canonical_json_bytes(
                        entry["inner_direction_workflow_ids"],
                        error_type=ResearchTaskCoordinatorActionError,
                        error_message="Claim Direction workflow IDs are not canonical JSON",
                    )
                ).hexdigest()
                intent = transaction.append_action_intent(
                    action_type=ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS,
                    execution_mode="CLAIM_DIRECTION_RUNTIME",
                    claim_direction_entry_id=str(entry["claim_direction_entry_id"]),
                    claim_direction_access_decision_id=str(
                        decision_bundle.decision["claim_direction_access_decision_id"]
                    ),
                    claim_direction_execution_release_sha256=str(
                        release["claim_direction_execution_release_sha256"]
                    ),
                    claim_direction_inner_workflow_ids_sha256=workflow_ids_sha256,
                    claim_direction_batch_digest=str(entry["batch_digest"]),
                )
                record = build_claim_direction_model_access_cancellation(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    researcher_id=str(preview["researcher_id"]),
                    cancellation_reason=str(preview["cancellation_reason"]),
                    confirmation=dict(preview["confirmation"]),
                    cancelled_at_utc=intent.occurred_at_utc,
                )
                stored = self._claim_direction_access.persist_cancellation(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    cancellation=record,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="claim_direction_model_access_cancellation",
                    child_result_id=str(record["claim_direction_access_cancellation_id"]),
                    child_artifact=stored.cancellation_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ClaimDirectionAccessError,
            ManagedClaimDirectionError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_claim_direction_proposal_action(
        self,
        *,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one authorized M4k Proposal attempt under a fixed stage root."""

        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS in bindings:
                    raise ResearchTaskCoordinatorActionError(
                        "Cancelled Claim Direction access cannot prepare a Proposal"
                    )
                if ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL in bindings:
                    return self._project_state(state)
                entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Proposal requires approved model access"
                    )
                entry_bundle = self._claim_direction_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                capacity = self._claim_direction_access.capacity_projection(
                    entry_bundle=entry_bundle
                )
                decision_bundle = self._claim_direction_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision = decision_bundle.decision
                if decision["action"] != "APPROVE":
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Proposal lacks access approval"
                    )
                candidates = [
                    item
                    for item in decision["model_plan"]["ClaimDirectionBatchProposal"]
                    if item["executor_identity_sha256"] == executor_identity
                ]
                if len(candidates) != 1:
                    raise ResearchTaskCoordinatorActionError(
                        "CLAIM_DIRECTION_STAGE_EXECUTOR_NOT_APPROVED"
                    )
                candidate = candidates[0]
                decision_intent = self._source_intent(state, decision_binding)
                release = build_claim_direction_execution_release(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._claim_direction_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["claim_direction_execution_release_id"]),
                )
                contexts = load_managed_claim_direction_contexts(
                    runs_root=self._runs_root,
                    entry_bundle=entry_bundle,
                )
                batch_request = build_claim_direction_batch_proposal_request(
                    entry_bundle=entry_bundle,
                    contexts=contexts,
                )
                metrics = claim_direction_batch_payload_metrics(batch_request)
                if (
                    metrics["input_tokens"] + int(capacity["host_wrapper_input_token_reserve"])
                    > candidate["executor_input_token_ceiling"]
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction exact Proposal request exceeds its approved input ceiling"
                    )
                attempt_id = (
                    "claim_direction_attempt_"
                    + _payload_sha256(
                        {
                            "task_id": task_id,
                            "claim_direction_entry_id": entry["claim_direction_entry_id"],
                            "claim_direction_access_decision_id": decision[
                                "claim_direction_access_decision_id"
                            ],
                            "claim_direction_execution_release_sha256": release[
                                "claim_direction_execution_release_sha256"
                            ],
                            "action_type": (
                                ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL.value
                            ),
                            "model_executor_identity_sha256": executor_identity,
                            "context_payload_sha256": metrics["canonical_sha256"],
                        }
                    )[:16]
                )
                workflow_ids_sha256 = hashlib.sha256(
                    canonical_json_bytes(
                        entry["inner_direction_workflow_ids"],
                        error_type=ResearchTaskCoordinatorActionError,
                        error_message=("Claim Direction workflow IDs are not canonical JSON"),
                    )
                ).hexdigest()
                identity_options = {
                    "execution_mode": "CLAIM_DIRECTION_RUNTIME",
                    "model_executor_identity_sha256": executor_identity,
                    "claim_direction_entry_id": entry["claim_direction_entry_id"],
                    "claim_direction_access_decision_id": decision[
                        "claim_direction_access_decision_id"
                    ],
                    "claim_direction_attempt_id": attempt_id,
                    "claim_direction_execution_release_sha256": release[
                        "claim_direction_execution_release_sha256"
                    ],
                    "claim_direction_inner_workflow_ids_sha256": workflow_ids_sha256,
                    "claim_direction_batch_digest": entry["batch_digest"],
                }
                pending = state.pending_action_intent
                if pending is not None:
                    if (
                        pending.schema_version != "9.0.0"
                        or pending.action_type
                        is not ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
                        or pending.claim_direction_attempt_id != attempt_id
                        or pending.model_executor_identity_sha256 != executor_identity
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "A different control action is already pending"
                        )
                    request, request_artifact = self._load_claim_direction_host_request(
                        state=state,
                        intent=pending,
                    )
                    if (
                        request["context_payload_sha256"] != metrics["canonical_sha256"]
                        or request["context_payload_byte_size"] != metrics["canonical_byte_size"]
                        or request["context_payload_input_tokens"] != metrics["input_tokens"]
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Pending Claim Direction Proposal payload drifted"
                        )
                    intent = pending
                else:
                    action_key, attempt_label = self._control.action_identity(
                        state=state,
                        action_type=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                        payload_sha256=str(metrics["canonical_sha256"]),
                        provider_config_identity_sha256=None,
                        decision_recorded_at_utc=None,
                        **identity_options,
                    )
                    session_artifact = state.events[0].session_artifact
                    if session_artifact is None:
                        raise ResearchTaskCoordinatorActionError(
                            "Control session event omitted its Artifact"
                        )
                    abstract_artifact = asdict(contexts[0].source_abstract_snapshot)
                    stage_leg = release["stage_legs"]["ClaimDirectionBatchProposal"]
                    request = build_claim_direction_model_action_request(
                        task_id=task_id,
                        control_session_id=state.session.control_session_id,
                        action_type=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                        action_key_sha256=action_key,
                        child_attempt_label=attempt_label,
                        context_payload_sha256=str(metrics["canonical_sha256"]),
                        context_payload_byte_size=int(metrics["canonical_byte_size"]),
                        context_payload_input_tokens=int(metrics["input_tokens"]),
                        control_session_artifact=session_artifact,
                        control_session_request_sha256=state.session.request_sha256,
                        action_predecessor_artifact=release_bundle.release_artifact,
                        registry_identities={
                            "managed_claim_direction_contract": entry["managed_contract_sha256"]
                        },
                        preexisting_result_ids=(),
                        model_executor_identity_sha256=executor_identity,
                        claim_direction_entry_id=entry["claim_direction_entry_id"],
                        claim_direction_entry_artifact=entry_bundle.artifact_index_artifact,
                        claim_direction_access_decision_id=decision[
                            "claim_direction_access_decision_id"
                        ],
                        claim_direction_access_decision_artifact=(
                            decision_bundle.decision_artifact
                        ),
                        claim_direction_execution_release_sha256=release[
                            "claim_direction_execution_release_sha256"
                        ],
                        claim_direction_execution_release_artifact=(
                            release_bundle.release_artifact
                        ),
                        claim_direction_attempt_id=attempt_id,
                        batch_digest=entry["batch_digest"],
                        managed_contract_sha256=entry["managed_contract_sha256"],
                        capacity_projection_sha256=capacity["capacity_projection_sha256"],
                        release_stage_leg_sha256=_payload_sha256(stage_leg),
                        approved_stage_executor_identities=stage_leg[
                            "allowed_executor_identity_sha256"
                        ],
                        model_plan_sha256=decision["model_plan_sha256"],
                        independent_review_minimum=decision["independent_review_minimum"],
                        external_data_artifact=abstract_artifact,
                        claim_direction_proposal_artifact=None,
                        executor_input_token_ceiling=candidate["executor_input_token_ceiling"],
                        executor_max_output_tokens=candidate["executor_max_output_tokens"],
                        requested_max_output_tokens=candidate["requested_max_output_tokens"],
                        output_tokenizer_id=candidate["output_tokenizer_id"],
                        output_tokenizer_version=candidate["output_tokenizer_version"],
                        tokenizer_descriptor_sha256=candidate["tokenizer_descriptor"][
                            "tokenizer_descriptor_sha256"
                        ],
                        per_attempt_cost_usd_ceiling=candidate["per_attempt_cost_usd_ceiling"],
                    )
                    request_artifact = self._model_actions.persist_request(request)
                    intent = transaction.append_action_intent(
                        action_type=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                        payload_sha256=str(metrics["canonical_sha256"]),
                        expected_action=(ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL),
                        model_action_request_artifact=request_artifact,
                        **identity_options,
                    )
                first = build_claim_direction_attempt_authorization(
                    request=request,
                    request_artifact=request_artifact,
                    attempt_index=1,
                    predecessor_rejection=None,
                )
                current = self._claim_direction_attempts.persist_authorization(
                    authorization=first,
                    request=request,
                    request_artifact=request_artifact,
                    predecessor_rejection=None,
                )
                first_rejection = self._claim_direction_attempts.load_rejection(
                    authorization_bundle=current
                )
                prior_rejections = []
                if first_rejection is not None:
                    prior_rejections.append(first_rejection)
                    if first_rejection.rejection["can_retry"] is not True:
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction Proposal attempts cannot continue safely"
                        )
                    second = build_claim_direction_attempt_authorization(
                        request=request,
                        request_artifact=request_artifact,
                        attempt_index=2,
                        predecessor_rejection=first_rejection,
                    )
                    current = self._claim_direction_attempts.persist_authorization(
                        authorization=second,
                        request=request,
                        request_artifact=request_artifact,
                        predecessor_rejection=first_rejection,
                    )
                    second_rejection = self._claim_direction_attempts.load_rejection(
                        authorization_bundle=current
                    )
                    if second_rejection is not None:
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction Proposal attempt envelope is exhausted"
                        )
                return {
                    "schema_version": "0.5.0",
                    "status": "CLAIM_DIRECTION_PROPOSAL_MODEL_RESULT_REQUIRED",
                    "task_id": task_id,
                    "control_revision": transaction.state().control_revision,
                    "action_type": intent.action_type.value,
                    "action_key_sha256": intent.action_key_sha256,
                    "child_attempt_label": intent.child_attempt_label,
                    "claim_direction_attempt_id": attempt_id,
                    "model_action_request": request,
                    "model_action_request_artifact": request_artifact,
                    "attempt_authorization": current.authorization,
                    "attempt_authorization_artifact": (current.authorization_artifact),
                    "prior_rejected_attempts": [item.rejection for item in prior_rejections],
                    "batch_request": batch_request,
                    "expected_stage_names": list(request["expected_stage_names"]),
                    "no_network": True,
                    "instructions": (
                        "Run only the exact ClaimDirectionBatchProposal payload once with "
                        "this single-use authorization, then return its structured output."
                    ),
                }
        except (
            ClaimDirectionAccessError,
            ClaimDirectionAttemptError,
            ManagedClaimDirectionBatchContractError,
            ManagedClaimDirectionError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_claim_direction_proposal_result(
        self,
        *,
        task_id: str,
        proposal_output: Mapping[str, Any] | str,
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Reject an invalid batch without side effects, or adopt one whole Proposal."""

        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                existing_binding = bindings.get(
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
                )
                if existing_binding is not None:
                    stored = self._claim_direction_proposals.load(
                        task_id=task_id,
                        bundle_id=str(existing_binding.child_result_id),
                    )
                    persisted = self._control.verify_child_artifact(
                        task_id=task_id,
                        artifact=stored.bundle["outer_proposal_artifact"],
                    )
                    if not isinstance(proposal_output, Mapping) or persisted != dict(
                        proposal_output
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Claim Direction Proposal differs from replay"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "9.0.0"
                    or intent.action_type
                    is not ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "No exact Claim Direction Proposal awaits a result"
                    )
                request, request_artifact = self._load_claim_direction_host_request(
                    state=state,
                    intent=intent,
                )
                entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Proposal lacks exact predecessors"
                    )
                entry_bundle = self._claim_direction_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                capacity = self._claim_direction_access.capacity_projection(
                    entry_bundle=entry_bundle
                )
                decision_bundle = self._claim_direction_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_claim_direction_execution_release(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._claim_direction_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["claim_direction_execution_release_id"]),
                )
                contexts = load_managed_claim_direction_contexts(
                    runs_root=self._runs_root,
                    entry_bundle=entry_bundle,
                )
                batch_request = build_claim_direction_batch_proposal_request(
                    entry_bundle=entry_bundle,
                    contexts=contexts,
                )
                request_metrics = claim_direction_batch_payload_metrics(batch_request)
                if (
                    request["context_payload_sha256"] != request_metrics["canonical_sha256"]
                    or request["context_payload_byte_size"]
                    != request_metrics["canonical_byte_size"]
                    or request["context_payload_input_tokens"] != request_metrics["input_tokens"]
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Proposal request bytes drifted before adoption"
                    )
                first = build_claim_direction_attempt_authorization(
                    request=request,
                    request_artifact=request_artifact,
                    attempt_index=1,
                    predecessor_rejection=None,
                )
                current = self._claim_direction_attempts.persist_authorization(
                    authorization=first,
                    request=request,
                    request_artifact=request_artifact,
                    predecessor_rejection=None,
                )
                prior_rejections = []
                first_rejection = self._claim_direction_attempts.load_rejection(
                    authorization_bundle=current
                )
                if first_rejection is not None:
                    prior_rejections.append(first_rejection)
                    second = build_claim_direction_attempt_authorization(
                        request=request,
                        request_artifact=request_artifact,
                        attempt_index=2,
                        predecessor_rejection=first_rejection,
                    )
                    current = self._claim_direction_attempts.persist_authorization(
                        authorization=second,
                        request=request,
                        request_artifact=request_artifact,
                        predecessor_rejection=first_rejection,
                    )
                    if (
                        self._claim_direction_attempts.load_rejection(authorization_bundle=current)
                        is not None
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction Proposal attempt envelope is exhausted"
                        )
                try:
                    normalized_host = validate_claim_direction_successful_attempt_host_assertion(
                        authorization_bundle=current,
                        host_assertion=host_assertion,
                    )
                except ClaimDirectionAttemptError as host_error:
                    assessment = inspect_claim_direction_attempt_host_assertion(
                        authorization_bundle=current,
                        host_assertion=host_assertion,
                    )
                    rejected = self._claim_direction_attempts.persist_rejection(
                        authorization_bundle=current,
                        model_output=proposal_output,
                        host_assertion=assessment["host_assertion"],
                        failure_code=(
                            "OUTPUT_ATTRIBUTION_LOST"
                            if not assessment["executor_matches_authorization"]
                            else "OUTPUT_SCHEMA_INVALID"
                        ),
                        failure_reason=str(host_error),
                        recorded_at_utc=_runtime_timestamp(self._now),
                    )
                    return {
                        "schema_version": "0.5.0",
                        "status": "CLAIM_DIRECTION_PROPOSAL_ATTEMPTS_EXHAUSTED",
                        "task_id": task_id,
                        "control_revision": state.control_revision,
                        "claim_direction_attempt_id": request["claim_direction_attempt_id"],
                        "rejected_attempt": rejected.rejection,
                        "inner_writes": 0,
                        "receipt_created": False,
                        "next_action": "RECORD_CLAIM_DIRECTION_ATTEMPT_FAILURE",
                    }
                validation_error: Exception | None = None
                inner_proposals = ()
                proposal: dict[str, Any] | None = None
                if isinstance(proposal_output, Mapping):
                    proposal = dict(proposal_output)
                    try:
                        validate_claim_direction_batch_response_envelope(
                            proposal,
                            requested_max_output_tokens=int(request["requested_max_output_tokens"]),
                        )
                        inner_proposals = split_and_validate_claim_direction_batch_proposal(
                            proposal,
                            entry_bundle=entry_bundle,
                            contexts=contexts,
                        )
                    except (
                        ClaimDirectionScreeningError,
                        ManagedClaimDirectionBatchContractError,
                        TypeError,
                        ValueError,
                    ) as error:
                        validation_error = error
                else:
                    validation_error = ManagedClaimDirectionBatchContractError(
                        "Claim Direction Proposal output is not a JSON object"
                    )
                if validation_error is not None:
                    rejected = self._claim_direction_attempts.persist_rejection(
                        authorization_bundle=current,
                        model_output=proposal_output,
                        host_assertion=normalized_host,
                        failure_code=(
                            "OUTPUT_TRUNCATED"
                            if isinstance(proposal_output, str)
                            else "OUTPUT_SCIENTIFIC_VALIDATION_FAILED"
                        ),
                        failure_reason=str(validation_error),
                        recorded_at_utc=_runtime_timestamp(self._now),
                    )
                    return {
                        "schema_version": "0.5.0",
                        "status": (
                            "CLAIM_DIRECTION_PROPOSAL_RETRY_AUTHORIZATION_REQUIRED"
                            if rejected.rejection["can_retry"]
                            else "CLAIM_DIRECTION_PROPOSAL_ATTEMPTS_EXHAUSTED"
                        ),
                        "task_id": task_id,
                        "control_revision": state.control_revision,
                        "claim_direction_attempt_id": request["claim_direction_attempt_id"],
                        "rejected_attempt": rejected.rejection,
                        "inner_writes": 0,
                        "receipt_created": False,
                        "next_action": (
                            "PREPARE_CLAIM_DIRECTION_BATCH_PROPOSAL_RETRY"
                            if rejected.rejection["can_retry"]
                            else "RECORD_CLAIM_DIRECTION_ATTEMPT_FAILURE"
                        ),
                    }
                assert proposal is not None
                proposal_artifact = self._claim_direction_proposals.persist_outer_proposal(
                    task_id=task_id,
                    attempt_id=str(request["claim_direction_attempt_id"]),
                    authorization_id=str(
                        current.authorization["claim_direction_attempt_authorization_id"]
                    ),
                    proposal=proposal,
                )
                inner_stage_index = []
                for claim, context, inner_proposal in zip(
                    entry["claims"],
                    contexts,
                    inner_proposals,
                    strict=True,
                ):
                    advanced = self._claim_direction_workflow.submit_proposal(
                        task_id=task_id,
                        workflow_id=context.workflow_id,
                        claim_direction_proposal=inner_proposal.to_dict(),
                    )
                    if advanced.get("status") != ("CLAIM_DIRECTION_SCIENTIFIC_REVIEW_REQUIRED"):
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction inner Proposal did not pass its local check"
                        )
                    persisted = self._claim_direction_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=context.workflow_id,
                        artifact_type="claim_direction_proposal",
                    )
                    check = self._claim_direction_workflow_store.load_stage(
                        task_id=task_id,
                        workflow_id=context.workflow_id,
                        artifact_type="claim_direction_check",
                    )
                    if persisted != inner_proposal.to_dict():
                        raise ResearchTaskCoordinatorActionError(
                            "Persisted Claim Direction inner Proposal drifted"
                        )
                    proposal_reference = asdict(
                        self._claim_direction_workflow_store.write_stage(
                            task_id=task_id,
                            workflow_id=context.workflow_id,
                            artifact_type="claim_direction_proposal",
                            payload=persisted,
                        )
                    )
                    check_reference = asdict(
                        self._claim_direction_workflow_store.write_stage(
                            task_id=task_id,
                            workflow_id=context.workflow_id,
                            artifact_type="claim_direction_check",
                            payload=check,
                        )
                    )
                    inner_stage_index.append(
                        {
                            "claim_ordinal": claim["claim_ordinal"],
                            "claim_id": claim["claim_id"],
                            "inner_direction_workflow_id": context.workflow_id,
                            "proposal_artifact": proposal_reference,
                            "deterministic_check_artifact": check_reference,
                        }
                    )
                bundle = build_managed_claim_direction_proposal_bundle(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    authorization_bundle=current,
                    prior_rejections=prior_rejections,
                    proposal=proposal,
                    proposal_artifact=proposal_artifact,
                    host_assertion=normalized_host,
                    inner_stage_index=inner_stage_index,
                )
                stored = self._claim_direction_proposals.persist_bundle(bundle)
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type="managed_claim_direction_proposal_bundle",
                    child_result_id=str(bundle["claim_direction_proposal_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    stage_receipts=(
                        {
                            **normalized_host,
                            "source_payload_sha256": request["context_payload_sha256"],
                            "predecessor_result_sha256": None,
                            "structured_result_sha256": (stored.artifact_index_artifact["sha256"]),
                        },
                    ),
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="managed_claim_direction_proposal_bundle",
                    child_result_id=str(bundle["claim_direction_proposal_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ClaimDirectionAccessError,
            ClaimDirectionAttemptError,
            ClaimDirectionScreeningError,
            ManagedClaimDirectionBatchContractError,
            ManagedClaimDirectionError,
            ManagedClaimDirectionResultError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def prepare_research_task_claim_direction_review_action(
        self,
        *,
        task_id: str,
        executor_assertion: Mapping[str, Any],
        host_runtime_observation: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare one authorized independent M4k Review attempt."""

        executor_identity = self._host_executor_identity(executor_assertion)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                if ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS in bindings:
                    raise ResearchTaskCoordinatorActionError(
                        "Cancelled Claim Direction access cannot prepare a Review"
                    )
                if ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW in bindings:
                    return self._project_state(state)
                proposal_binding = bindings.get(
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
                )
                entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS)
                if proposal_binding is None or entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Review requires a bound Proposal"
                    )
                proposal_bundle = self._claim_direction_proposals.load(
                    task_id=task_id,
                    bundle_id=str(proposal_binding.child_result_id),
                )
                entry_bundle = self._claim_direction_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                capacity = self._claim_direction_access.capacity_projection(
                    entry_bundle=entry_bundle
                )
                decision_bundle = self._claim_direction_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision = decision_bundle.decision
                if decision["action"] != "APPROVE":
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Review lacks access approval"
                    )
                candidates = [
                    item
                    for item in decision["model_plan"]["ClaimDirectionBatchReview"]
                    if item["executor_identity_sha256"] == executor_identity
                ]
                if len(candidates) != 1:
                    raise ResearchTaskCoordinatorActionError(
                        "CLAIM_DIRECTION_STAGE_EXECUTOR_NOT_APPROVED"
                    )
                candidate = candidates[0]
                decision_intent = self._source_intent(state, decision_binding)
                release = build_claim_direction_execution_release(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._claim_direction_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["claim_direction_execution_release_id"]),
                )
                contexts = load_managed_claim_direction_contexts(
                    runs_root=self._runs_root,
                    entry_bundle=entry_bundle,
                )
                proposal_payload = self._control.verify_child_artifact(
                    task_id=task_id,
                    artifact=proposal_bundle.bundle["outer_proposal_artifact"],
                )
                batch_request = build_claim_direction_batch_review_request(
                    entry_bundle=entry_bundle,
                    contexts=contexts,
                    proposal=proposal_payload,
                )
                metrics = claim_direction_batch_payload_metrics(batch_request)
                if (
                    metrics["input_tokens"] + int(capacity["host_wrapper_input_token_reserve"])
                    > candidate["executor_input_token_ceiling"]
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction exact Review request exceeds its approved input ceiling"
                    )
                runtime_profile = candidate.get("host_runtime_profile")
                runtime_preflight: dict[str, Any] | None = None
                if runtime_profile is None:
                    if host_runtime_observation is not None:
                        raise ResearchTaskCoordinatorActionError(
                            "Legacy Claim Direction Review cannot claim R1 Host preflight"
                        )
                else:
                    required_observation_fields = {
                        "observed_host_client_version",
                        "observed_executable_name",
                        "observed_environment_controls",
                        "observed_cli_controls",
                        "host_session_label_sha256",
                        "checked_at_utc",
                    }
                    if (
                        host_runtime_observation is None
                        or set(host_runtime_observation) != required_observation_fields
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction R1 Review requires the exact Host runtime observation"
                        )
                    runtime_preflight = build_claim_direction_host_runtime_preflight(
                        task_id=task_id,
                        stage_name="ClaimDirectionBatchReview",
                        action_type=(ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value),
                        context_payload_sha256=str(metrics["canonical_sha256"]),
                        model_executor_identity_sha256=executor_identity,
                        profile=runtime_profile,
                        observed_host_client_version=str(
                            host_runtime_observation["observed_host_client_version"]
                        ),
                        observed_executable_name=str(
                            host_runtime_observation["observed_executable_name"]
                        ),
                        observed_environment_controls=dict(
                            host_runtime_observation["observed_environment_controls"]
                        ),
                        observed_cli_controls=dict(
                            host_runtime_observation["observed_cli_controls"]
                        ),
                        host_session_label_sha256=str(
                            host_runtime_observation["host_session_label_sha256"]
                        ),
                        checked_at_utc=str(host_runtime_observation["checked_at_utc"]),
                    )
                attempt_id = (
                    "claim_direction_attempt_"
                    + _payload_sha256(
                        {
                            "task_id": task_id,
                            "claim_direction_entry_id": entry["claim_direction_entry_id"],
                            "claim_direction_access_decision_id": decision[
                                "claim_direction_access_decision_id"
                            ],
                            "claim_direction_execution_release_sha256": release[
                                "claim_direction_execution_release_sha256"
                            ],
                            "claim_direction_proposal_bundle_id": proposal_bundle.bundle[
                                "claim_direction_proposal_bundle_id"
                            ],
                            "action_type": (
                                ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value
                            ),
                            "model_executor_identity_sha256": executor_identity,
                            "context_payload_sha256": metrics["canonical_sha256"],
                        }
                    )[:16]
                )
                workflow_ids_sha256 = hashlib.sha256(
                    canonical_json_bytes(
                        entry["inner_direction_workflow_ids"],
                        error_type=ResearchTaskCoordinatorActionError,
                        error_message=("Claim Direction workflow IDs are not canonical JSON"),
                    )
                ).hexdigest()
                identity_options = {
                    "execution_mode": "CLAIM_DIRECTION_RUNTIME",
                    "model_executor_identity_sha256": executor_identity,
                    "claim_direction_entry_id": entry["claim_direction_entry_id"],
                    "claim_direction_access_decision_id": decision[
                        "claim_direction_access_decision_id"
                    ],
                    "claim_direction_attempt_id": attempt_id,
                    "claim_direction_execution_release_sha256": release[
                        "claim_direction_execution_release_sha256"
                    ],
                    "claim_direction_inner_workflow_ids_sha256": workflow_ids_sha256,
                    "claim_direction_proposal_bundle_id": proposal_bundle.bundle[
                        "claim_direction_proposal_bundle_id"
                    ],
                    "claim_direction_batch_digest": entry["batch_digest"],
                }
                pending = state.pending_action_intent
                if pending is not None:
                    if (
                        pending.schema_version != "9.0.0"
                        or pending.action_type
                        is not ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
                        or pending.claim_direction_attempt_id != attempt_id
                        or pending.model_executor_identity_sha256 != executor_identity
                        or pending.claim_direction_proposal_bundle_id
                        != proposal_bundle.bundle["claim_direction_proposal_bundle_id"]
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "A different control action is already pending"
                        )
                    request, request_artifact = self._load_claim_direction_host_request(
                        state=state,
                        intent=pending,
                    )
                    if (
                        request["context_payload_sha256"] != metrics["canonical_sha256"]
                        or request["context_payload_byte_size"] != metrics["canonical_byte_size"]
                        or request["context_payload_input_tokens"] != metrics["input_tokens"]
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Pending Claim Direction Review payload drifted"
                        )
                    if runtime_profile is not None and (
                        request.get("schema_version") != "0.6.0"
                        or request.get("host_runtime_profile_sha256")
                        != runtime_profile["host_runtime_profile_sha256"]
                        or request.get("host_runtime_preflight_sha256")
                        != runtime_preflight["host_runtime_preflight_sha256"]
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Pending Claim Direction R1 Host preflight drifted"
                        )
                    intent = pending
                else:
                    action_key, attempt_label = self._control.action_identity(
                        state=state,
                        action_type=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                        payload_sha256=str(metrics["canonical_sha256"]),
                        provider_config_identity_sha256=None,
                        decision_recorded_at_utc=None,
                        **identity_options,
                    )
                    session_artifact = state.events[0].session_artifact
                    if session_artifact is None:
                        raise ResearchTaskCoordinatorActionError(
                            "Control session event omitted its Artifact"
                        )
                    stage_leg = release["stage_legs"]["ClaimDirectionBatchReview"]
                    request = build_claim_direction_model_action_request(
                        task_id=task_id,
                        control_session_id=state.session.control_session_id,
                        action_type=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                        action_key_sha256=action_key,
                        child_attempt_label=attempt_label,
                        context_payload_sha256=str(metrics["canonical_sha256"]),
                        context_payload_byte_size=int(metrics["canonical_byte_size"]),
                        context_payload_input_tokens=int(metrics["input_tokens"]),
                        control_session_artifact=session_artifact,
                        control_session_request_sha256=state.session.request_sha256,
                        action_predecessor_artifact=proposal_bundle.artifact_index_artifact,
                        registry_identities={
                            "managed_claim_direction_contract": entry["managed_contract_sha256"]
                        },
                        preexisting_result_ids=(
                            proposal_bundle.bundle["claim_direction_proposal_bundle_id"],
                        ),
                        model_executor_identity_sha256=executor_identity,
                        claim_direction_entry_id=entry["claim_direction_entry_id"],
                        claim_direction_entry_artifact=entry_bundle.artifact_index_artifact,
                        claim_direction_access_decision_id=decision[
                            "claim_direction_access_decision_id"
                        ],
                        claim_direction_access_decision_artifact=(
                            decision_bundle.decision_artifact
                        ),
                        claim_direction_execution_release_sha256=release[
                            "claim_direction_execution_release_sha256"
                        ],
                        claim_direction_execution_release_artifact=(
                            release_bundle.release_artifact
                        ),
                        claim_direction_attempt_id=attempt_id,
                        batch_digest=entry["batch_digest"],
                        managed_contract_sha256=entry["managed_contract_sha256"],
                        capacity_projection_sha256=capacity["capacity_projection_sha256"],
                        release_stage_leg_sha256=_payload_sha256(stage_leg),
                        approved_stage_executor_identities=stage_leg[
                            "allowed_executor_identity_sha256"
                        ],
                        model_plan_sha256=decision["model_plan_sha256"],
                        independent_review_minimum=decision["independent_review_minimum"],
                        external_data_artifact=asdict(contexts[0].source_abstract_snapshot),
                        claim_direction_proposal_artifact=(proposal_bundle.artifact_index_artifact),
                        executor_input_token_ceiling=candidate["executor_input_token_ceiling"],
                        executor_max_output_tokens=candidate["executor_max_output_tokens"],
                        requested_max_output_tokens=candidate["requested_max_output_tokens"],
                        output_tokenizer_id=candidate["output_tokenizer_id"],
                        output_tokenizer_version=candidate["output_tokenizer_version"],
                        tokenizer_descriptor_sha256=candidate["tokenizer_descriptor"][
                            "tokenizer_descriptor_sha256"
                        ],
                        per_attempt_cost_usd_ceiling=candidate["per_attempt_cost_usd_ceiling"],
                        host_runtime_profile=runtime_profile,
                        host_runtime_preflight=runtime_preflight,
                    )
                    request_artifact = self._model_actions.persist_request(request)
                    intent = transaction.append_action_intent(
                        action_type=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                        payload_sha256=str(metrics["canonical_sha256"]),
                        expected_action=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                        model_action_request_artifact=request_artifact,
                        **identity_options,
                    )
                first = build_claim_direction_attempt_authorization(
                    request=request,
                    request_artifact=request_artifact,
                    attempt_index=1,
                    predecessor_rejection=None,
                )
                current = self._claim_direction_attempts.persist_authorization(
                    authorization=first,
                    request=request,
                    request_artifact=request_artifact,
                    predecessor_rejection=None,
                )
                first_rejection = self._claim_direction_attempts.load_rejection(
                    authorization_bundle=current
                )
                prior_rejections = []
                if first_rejection is not None:
                    prior_rejections.append(first_rejection)
                    if first_rejection.rejection["can_retry"] is not True:
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction Review attempts cannot continue safely"
                        )
                    second = build_claim_direction_attempt_authorization(
                        request=request,
                        request_artifact=request_artifact,
                        attempt_index=2,
                        predecessor_rejection=first_rejection,
                    )
                    current = self._claim_direction_attempts.persist_authorization(
                        authorization=second,
                        request=request,
                        request_artifact=request_artifact,
                        predecessor_rejection=first_rejection,
                    )
                    if (
                        self._claim_direction_attempts.load_rejection(authorization_bundle=current)
                        is not None
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction Review attempt envelope is exhausted"
                        )
                prepared = {
                    "schema_version": request["schema_version"],
                    "status": "CLAIM_DIRECTION_REVIEW_MODEL_RESULT_REQUIRED",
                    "task_id": task_id,
                    "control_revision": transaction.state().control_revision,
                    "action_type": intent.action_type.value,
                    "action_key_sha256": intent.action_key_sha256,
                    "child_attempt_label": intent.child_attempt_label,
                    "claim_direction_attempt_id": attempt_id,
                    "model_action_request": request,
                    "model_action_request_artifact": request_artifact,
                    "attempt_authorization": current.authorization,
                    "attempt_authorization_artifact": current.authorization_artifact,
                    "prior_rejected_attempts": [item.rejection for item in prior_rejections],
                    "batch_request": batch_request,
                    "expected_stage_names": list(request["expected_stage_names"]),
                    "no_network": True,
                    "instructions": (
                        "Run only the exact ClaimDirectionBatchReview payload once with "
                        "this single-use authorization in a different Host session, then "
                        "return its structured output."
                    ),
                }
                if runtime_profile is not None:
                    prepared.update(
                        {
                            "host_runtime_profile": runtime_profile,
                            "host_runtime_preflight": runtime_preflight,
                            "launch_environment_controls": runtime_profile["environment_controls"],
                            "launch_cli_controls": runtime_profile["cli_controls"],
                            "cost_control_semantics": runtime_profile["cost_control_semantics"],
                            "hard_pre_request_cost_cap": False,
                        }
                    )
                return prepared
        except (
            ClaimDirectionAccessError,
            ClaimDirectionAttemptError,
            ClaimDirectionHostRuntimeError,
            ClaimDirectionScreeningError,
            ManagedClaimDirectionBatchContractError,
            ManagedClaimDirectionError,
            ManagedClaimDirectionResultError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_claim_direction_review_result(
        self,
        *,
        task_id: str,
        review_output: Mapping[str, Any] | str,
        host_assertion: Mapping[str, Any],
        host_runtime_usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reject an invalid Review batch or adopt all exact inner terminal manifests."""

        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                existing_binding = bindings.get(ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW)
                if existing_binding is not None:
                    stored = self._claim_direction_results.load(
                        task_id=task_id,
                        bundle_id=str(existing_binding.child_result_id),
                    )
                    persisted = self._control.verify_child_artifact(
                        task_id=task_id,
                        artifact=stored.bundle["outer_review_artifact"],
                    )
                    if not isinstance(review_output, Mapping) or persisted != dict(review_output):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Claim Direction Review differs from replay"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "9.0.0"
                    or intent.action_type is not ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "No exact Claim Direction Review awaits a result"
                    )
                request, request_artifact = self._load_claim_direction_host_request(
                    state=state,
                    intent=intent,
                )
                entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS)
                proposal_binding = bindings.get(
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
                )
                if entry_binding is None or decision_binding is None or proposal_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Review lacks exact predecessors"
                    )
                entry_bundle = self._claim_direction_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                entry = entry_bundle.entry
                capacity = self._claim_direction_access.capacity_projection(
                    entry_bundle=entry_bundle
                )
                decision_bundle = self._claim_direction_access.load_decision(
                    entry_bundle=entry_bundle
                )
                decision_intent = self._source_intent(state, decision_binding)
                release = build_claim_direction_execution_release(
                    entry_bundle=entry_bundle,
                    capacity_projection=capacity,
                    decision_bundle=decision_bundle,
                    source_control_revision=decision_intent.control_revision,
                    source_control_event_sha256=control_event_sha256(decision_intent),
                )
                release_bundle = self._claim_direction_access.load_release(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_id=str(release["claim_direction_execution_release_id"]),
                )
                proposal_bundle = self._claim_direction_proposals.load(
                    task_id=task_id,
                    bundle_id=str(proposal_binding.child_result_id),
                )
                proposal_payload = self._control.verify_child_artifact(
                    task_id=task_id,
                    artifact=proposal_bundle.bundle["outer_proposal_artifact"],
                )
                contexts = load_managed_claim_direction_contexts(
                    runs_root=self._runs_root,
                    entry_bundle=entry_bundle,
                )
                batch_request = build_claim_direction_batch_review_request(
                    entry_bundle=entry_bundle,
                    contexts=contexts,
                    proposal=proposal_payload,
                )
                request_metrics = claim_direction_batch_payload_metrics(batch_request)
                if (
                    request["context_payload_sha256"] != request_metrics["canonical_sha256"]
                    or request["context_payload_byte_size"]
                    != request_metrics["canonical_byte_size"]
                    or request["context_payload_input_tokens"] != request_metrics["input_tokens"]
                    or request["claim_direction_proposal_artifact"]
                    != proposal_bundle.artifact_index_artifact
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction Review request bytes drifted before adoption"
                    )
                first = build_claim_direction_attempt_authorization(
                    request=request,
                    request_artifact=request_artifact,
                    attempt_index=1,
                    predecessor_rejection=None,
                )
                current = self._claim_direction_attempts.persist_authorization(
                    authorization=first,
                    request=request,
                    request_artifact=request_artifact,
                    predecessor_rejection=None,
                )
                prior_rejections = []
                first_rejection = self._claim_direction_attempts.load_rejection(
                    authorization_bundle=current
                )
                if first_rejection is not None:
                    prior_rejections.append(first_rejection)
                    second = build_claim_direction_attempt_authorization(
                        request=request,
                        request_artifact=request_artifact,
                        attempt_index=2,
                        predecessor_rejection=first_rejection,
                    )
                    current = self._claim_direction_attempts.persist_authorization(
                        authorization=second,
                        request=request,
                        request_artifact=request_artifact,
                        predecessor_rejection=first_rejection,
                    )
                    if (
                        self._claim_direction_attempts.load_rejection(authorization_bundle=current)
                        is not None
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction Review attempt envelope is exhausted"
                        )
                effective_host_assertion = host_assertion
                host_usage_report: dict[str, Any] | None = None
                host_usage_report_artifact: dict[str, Any] | None = None

                def reject_r1_runtime(
                    *,
                    failure_reason: str,
                    rejection_host_assertion: Mapping[str, Any],
                ) -> dict[str, Any]:
                    rejected = self._claim_direction_attempts.persist_rejection(
                        authorization_bundle=current,
                        model_output=review_output,
                        host_assertion=rejection_host_assertion,
                        failure_code="HOST_RUNTIME_ENVELOPE_BREACH",
                        failure_reason=failure_reason,
                        recorded_at_utc=_runtime_timestamp(self._now),
                        host_usage_report=host_usage_report,
                        host_usage_report_artifact=host_usage_report_artifact,
                    )
                    return {
                        "schema_version": "0.6.0",
                        "status": "CLAIM_DIRECTION_REVIEW_ATTEMPTS_EXHAUSTED",
                        "task_id": task_id,
                        "control_revision": state.control_revision,
                        "claim_direction_attempt_id": request["claim_direction_attempt_id"],
                        "rejected_attempt": rejected.rejection,
                        "host_usage_report": host_usage_report,
                        "host_usage_report_artifact": host_usage_report_artifact,
                        "inner_writes": 0,
                        "receipt_created": False,
                        "next_action": "RECORD_CLAIM_DIRECTION_ATTEMPT_FAILURE",
                    }

                if request["schema_version"] == "0.6.0":
                    profile = request["host_runtime_profile"]
                    preflight = request["host_runtime_preflight"]
                    fallback_host_assertion = {
                        "stage_name": "ClaimDirectionBatchReview",
                        "host_tool_name": "claude_code",
                        "host_bridge_contract_version": "0.6.0",
                        "model_provider_label": profile["model_provider_label"],
                        "model_name_label": profile["model_name_label"],
                        "host_client_label": profile["host_client_label"],
                        "host_session_label_sha256": preflight["host_session_label_sha256"],
                        "usage_disposition": "UNAVAILABLE",
                        "input_tokens": None,
                        "output_tokens": None,
                        "cost_usd": None,
                    }
                    if (
                        host_runtime_usage is None
                        or set(host_runtime_usage)
                        != {
                            "terminal_reason",
                            "structured_output_present",
                            "per_model_usage",
                        }
                        or not isinstance(
                            host_runtime_usage.get("structured_output_present"),
                            bool,
                        )
                        or not isinstance(host_runtime_usage.get("per_model_usage"), list)
                    ):
                        return reject_r1_runtime(
                            failure_reason=(
                                "Claim Direction R1 Review omitted the exact per-model "
                                "Host usage fields."
                            ),
                            rejection_host_assertion=fallback_host_assertion,
                        )
                    try:
                        host_usage_report = build_claim_direction_host_usage_report(
                            task_id=task_id,
                            stage_name="ClaimDirectionBatchReview",
                            claim_direction_attempt_authorization_id=current.authorization[
                                "claim_direction_attempt_authorization_id"
                            ],
                            authorization_sha256=current.authorization["authorization_sha256"],
                            attempt_token_sha256=current.authorization["attempt_token_sha256"],
                            profile=profile,
                            preflight=preflight,
                            terminal_reason=str(host_runtime_usage["terminal_reason"]),
                            structured_output_present=host_runtime_usage[
                                "structured_output_present"
                            ],
                            per_model_usage=host_runtime_usage["per_model_usage"],
                            recorded_at_utc=_runtime_timestamp(self._now),
                        )
                    except ClaimDirectionHostRuntimeError as error:
                        return reject_r1_runtime(
                            failure_reason=str(error),
                            rejection_host_assertion=fallback_host_assertion,
                        )
                    host_usage_report_artifact = (
                        self._claim_direction_attempts.persist_host_usage_report(
                            authorization_bundle=current,
                            report=host_usage_report,
                            profile=profile,
                            preflight=preflight,
                        )
                    )
                    effective_host_assertion = {
                        **fallback_host_assertion,
                        "usage_disposition": "HOST_REPORTED",
                        "input_tokens": sum(
                            item["input_tokens"] for item in host_usage_report["per_model_usage"]
                        ),
                        "output_tokens": host_usage_report["total_output_tokens"],
                        "cost_usd": host_usage_report["total_cost_usd"],
                    }
                    if host_usage_report["adoption_eligible"] is not True:
                        return reject_r1_runtime(
                            failure_reason=(
                                "Claim Direction R1 Host usage breached: "
                                + ",".join(host_usage_report["usage_envelope_breaches"])
                            ),
                            rejection_host_assertion=effective_host_assertion,
                        )
                    try:
                        observed_host = inspect_claim_direction_attempt_host_assertion(
                            authorization_bundle=current,
                            host_assertion=host_assertion,
                        )["host_assertion"]
                    except ClaimDirectionAttemptError:
                        observed_host = None
                    if observed_host != effective_host_assertion:
                        return reject_r1_runtime(
                            failure_reason=(
                                "Claim Direction R1 Host assertion differs from its "
                                "per-model usage report."
                            ),
                            rejection_host_assertion=fallback_host_assertion,
                        )
                elif host_runtime_usage is not None:
                    raise ResearchTaskCoordinatorActionError(
                        "Legacy Claim Direction Review cannot claim R1 Host usage"
                    )
                try:
                    normalized_host = validate_claim_direction_successful_attempt_host_assertion(
                        authorization_bundle=current,
                        host_assertion=effective_host_assertion,
                    )
                except ClaimDirectionAttemptError as host_error:
                    assessment = inspect_claim_direction_attempt_host_assertion(
                        authorization_bundle=current,
                        host_assertion=host_assertion,
                    )
                    rejected = self._claim_direction_attempts.persist_rejection(
                        authorization_bundle=current,
                        model_output=review_output,
                        host_assertion=assessment["host_assertion"],
                        failure_code=(
                            "OUTPUT_ATTRIBUTION_LOST"
                            if not assessment["executor_matches_authorization"]
                            else "OUTPUT_SCHEMA_INVALID"
                        ),
                        failure_reason=str(host_error),
                        recorded_at_utc=_runtime_timestamp(self._now),
                    )
                    return {
                        "schema_version": "0.5.0",
                        "status": "CLAIM_DIRECTION_REVIEW_ATTEMPTS_EXHAUSTED",
                        "task_id": task_id,
                        "control_revision": state.control_revision,
                        "claim_direction_attempt_id": request["claim_direction_attempt_id"],
                        "rejected_attempt": rejected.rejection,
                        "inner_writes": 0,
                        "receipt_created": False,
                        "next_action": "RECORD_CLAIM_DIRECTION_ATTEMPT_FAILURE",
                    }
                if (
                    normalized_host["host_session_label_sha256"]
                    == proposal_bundle.bundle["proposal_host_assertion"][
                        "host_session_label_sha256"
                    ]
                ):
                    rejected = self._claim_direction_attempts.persist_rejection(
                        authorization_bundle=current,
                        model_output=review_output,
                        host_assertion=normalized_host,
                        failure_code="OUTPUT_ATTRIBUTION_LOST",
                        failure_reason=(
                            "Claim Direction Review used the Proposal Host session and is "
                            "not independently attributable."
                        ),
                        recorded_at_utc=_runtime_timestamp(self._now),
                    )
                    return {
                        "schema_version": "0.5.0",
                        "status": "CLAIM_DIRECTION_REVIEW_ATTEMPTS_EXHAUSTED",
                        "task_id": task_id,
                        "control_revision": state.control_revision,
                        "claim_direction_attempt_id": request["claim_direction_attempt_id"],
                        "rejected_attempt": rejected.rejection,
                        "inner_writes": 0,
                        "receipt_created": False,
                        "next_action": "RECORD_CLAIM_DIRECTION_ATTEMPT_FAILURE",
                    }
                validation_error: Exception | None = None
                inner_proposals = ()
                inner_reviews = ()
                review: dict[str, Any] | None = None
                if isinstance(review_output, Mapping):
                    review = dict(review_output)
                    try:
                        validate_claim_direction_batch_response_envelope(
                            review,
                            requested_max_output_tokens=int(request["requested_max_output_tokens"]),
                        )
                        inner_proposals = split_and_validate_claim_direction_batch_proposal(
                            proposal_payload,
                            entry_bundle=entry_bundle,
                            contexts=contexts,
                        )
                        inner_reviews = split_and_validate_claim_direction_batch_review(
                            review,
                            entry_bundle=entry_bundle,
                            contexts=contexts,
                            proposals=inner_proposals,
                        )
                    except (
                        ClaimDirectionScreeningError,
                        ManagedClaimDirectionBatchContractError,
                        TypeError,
                        ValueError,
                    ) as error:
                        validation_error = error
                else:
                    validation_error = ManagedClaimDirectionBatchContractError(
                        "Claim Direction Review output is not a JSON object"
                    )
                if validation_error is not None:
                    rejected = self._claim_direction_attempts.persist_rejection(
                        authorization_bundle=current,
                        model_output=review_output,
                        host_assertion=normalized_host,
                        failure_code=(
                            "OUTPUT_TRUNCATED"
                            if isinstance(review_output, str)
                            else "OUTPUT_SCIENTIFIC_VALIDATION_FAILED"
                        ),
                        failure_reason=str(validation_error),
                        recorded_at_utc=_runtime_timestamp(self._now),
                    )
                    return {
                        "schema_version": "0.5.0",
                        "status": (
                            "CLAIM_DIRECTION_REVIEW_RETRY_AUTHORIZATION_REQUIRED"
                            if rejected.rejection["can_retry"]
                            else "CLAIM_DIRECTION_REVIEW_ATTEMPTS_EXHAUSTED"
                        ),
                        "task_id": task_id,
                        "control_revision": state.control_revision,
                        "claim_direction_attempt_id": request["claim_direction_attempt_id"],
                        "rejected_attempt": rejected.rejection,
                        "inner_writes": 0,
                        "receipt_created": False,
                        "next_action": (
                            "PREPARE_CLAIM_DIRECTION_BATCH_REVIEW_RETRY"
                            if rejected.rejection["can_retry"]
                            else "RECORD_CLAIM_DIRECTION_ATTEMPT_FAILURE"
                        ),
                    }
                assert review is not None
                expected_terminal_ids = []
                for context, inner_review in zip(contexts, inner_reviews, strict=True):
                    review_payload = inner_review.to_dict()
                    review_hash = _payload_sha256(review_payload)
                    terminal_id = (
                        "direction_screening_"
                        + hashlib.sha256(
                            f"{context.workflow_id}:{review_hash}".encode()
                        ).hexdigest()[:16]
                    )
                    expected_terminal_ids.append(terminal_id)
                    workflow_root = self._runs_root / task_id / "workflows" / context.workflow_id
                    persisted_review_path = workflow_root / "claim_direction_scientific_review.json"
                    if persisted_review_path.exists() and (
                        self._claim_direction_workflow_store.load_stage(
                            task_id=task_id,
                            workflow_id=context.workflow_id,
                            artifact_type="claim_direction_scientific_review",
                        )
                        != review_payload
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Claim Direction inner Review bytes conflict"
                        )
                    final_root = workflow_root / "final"
                    existing_terminal_ids = (
                        sorted(item.name for item in final_root.iterdir() if item.is_dir())
                        if final_root.exists()
                        else []
                    )
                    if existing_terminal_ids not in ([], [terminal_id]):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Claim Direction terminal identity conflicts"
                        )
                review_artifact = self._claim_direction_results.persist_outer_review(
                    task_id=task_id,
                    attempt_id=str(request["claim_direction_attempt_id"]),
                    authorization_id=str(
                        current.authorization["claim_direction_attempt_authorization_id"]
                    ),
                    review=review,
                )
                inner_terminal_index = []
                for claim, context, inner_review, terminal_id in zip(
                    entry["claims"],
                    contexts,
                    inner_reviews,
                    expected_terminal_ids,
                    strict=True,
                ):
                    final_directory = (
                        self._runs_root
                        / task_id
                        / "workflows"
                        / context.workflow_id
                        / "final"
                        / terminal_id
                    )
                    if final_directory.exists():
                        manifest = self._claim_direction_workflow_store.load_manifest(
                            task_id=task_id,
                            workflow_id=context.workflow_id,
                            direction_screening_id=terminal_id,
                        )
                        if (
                            self._claim_direction_workflow_store.load_stage(
                                task_id=task_id,
                                workflow_id=context.workflow_id,
                                artifact_type="claim_direction_scientific_review",
                            )
                            != inner_review.to_dict()
                        ):
                            raise ResearchTaskCoordinatorActionError(
                                "Recovered Claim Direction terminal Review drifted"
                            )
                        manifest_payload = manifest.to_dict()
                    else:
                        advanced = self._claim_direction_workflow.finalize_review(
                            task_id=task_id,
                            workflow_id=context.workflow_id,
                            scientific_review=inner_review.to_dict(),
                        )
                        manifest_payload = dict(advanced["claim_direction_manifest"])
                        if manifest_payload["direction_screening_id"] != terminal_id:
                            raise ResearchTaskCoordinatorActionError(
                                "Claim Direction terminal identity drifted during finalize"
                            )
                    workflow_root = self._runs_root / task_id / "workflows" / context.workflow_id
                    review_reference = asdict(
                        self._claim_direction_workflow_store.reference(
                            workflow_root / "claim_direction_scientific_review.json",
                            artifact_type="claim_direction_scientific_review",
                        )
                    )
                    manifest_reference = asdict(
                        self._claim_direction_workflow_store.reference(
                            final_directory / "claim_direction_manifest.json",
                            artifact_type="claim_direction_manifest",
                        )
                    )
                    index_reference = asdict(
                        self._claim_direction_workflow_store.reference(
                            final_directory / "artifact_index.json",
                            artifact_type="claim_direction_manifest_artifact_index",
                        )
                    )
                    inner_terminal_index.append(
                        {
                            "claim_ordinal": claim["claim_ordinal"],
                            "claim_id": claim["claim_id"],
                            "inner_direction_workflow_id": context.workflow_id,
                            "direction_screening_id": terminal_id,
                            "review_artifact": review_reference,
                            "manifest": manifest_payload,
                            "manifest_artifact": manifest_reference,
                            "manifest_index_artifact": index_reference,
                        }
                    )
                bundle = build_managed_claim_direction_result_bundle(
                    entry_bundle=entry_bundle,
                    decision_bundle=decision_bundle,
                    release_bundle=release_bundle,
                    proposal_bundle=proposal_bundle,
                    proposal_payload=proposal_payload,
                    review_request=request,
                    review_request_artifact=request_artifact,
                    review_intent=intent,
                    authorization_bundle=current,
                    prior_rejections=prior_rejections,
                    review=review,
                    review_artifact=review_artifact,
                    review_host_assertion=normalized_host,
                    inner_terminal_index=inner_terminal_index,
                    host_usage_report=host_usage_report,
                    host_usage_report_artifact=host_usage_report_artifact,
                )
                stored = self._claim_direction_results.persist_bundle(bundle)
                independence_predecessor = proposal_bundle.bundle["proposal_host_assertion"]
                receipt = build_model_action_receipt(
                    request=request,
                    request_artifact=request_artifact,
                    source_action_intent=intent,
                    child_result_type="managed_claim_direction_result_bundle",
                    child_result_id=str(bundle["claim_direction_result_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    independence_predecessor=independence_predecessor,
                    stage_receipts=(
                        {
                            **normalized_host,
                            "source_payload_sha256": request["context_payload_sha256"],
                            "predecessor_result_sha256": None,
                            "structured_result_sha256": (stored.artifact_index_artifact["sha256"]),
                            "independence_assurance": bundle["actual_independence_assurance"],
                        },
                    ),
                )
                receipt_artifact = self._model_actions.persist_receipt(receipt)
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="managed_claim_direction_result_bundle",
                    child_result_id=str(bundle["claim_direction_result_bundle_id"]),
                    child_artifact=stored.artifact_index_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ClaimDirectionAccessError,
            ClaimDirectionAttemptError,
            ClaimDirectionHostRuntimeError,
            ClaimDirectionScreeningError,
            ManagedClaimDirectionBatchContractError,
            ManagedClaimDirectionError,
            ManagedClaimDirectionResultError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def decide_research_task_claim_direction_result(
        self,
        *,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record the final M4k researcher decision without running Appraisal."""

        from pca_research_agent.coordinator.claim_direction_snapshot import (
            persist_decision_snapshot,
        )

        def saved_projection(state: ControlState) -> dict[str, Any]:
            snapshot = self._project_state(state)
            persist_decision_snapshot(self._runs_root, snapshot)
            return snapshot

        required = {
            "action",
            "accepted_for_appraisal_entry_preparation",
            "researcher_id",
            "decision_reason",
            "confirmations",
        }
        if set(researcher_decision) != required or not isinstance(
            researcher_decision.get("confirmations"), Mapping
        ):
            raise ResearchTaskCoordinatorActionError(
                "Claim Direction result decision has invalid fields"
            )
        accepted = researcher_decision["accepted_for_appraisal_entry_preparation"]
        if not isinstance(accepted, list):
            raise ResearchTaskCoordinatorActionError(
                "Claim Direction accepted claim IDs must be a list"
            )
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                review_binding = bindings.get(ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW)
                if review_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction result decision requires a bound ResultBundle"
                    )
                result_bundle = self._claim_direction_results.load(
                    task_id=task_id,
                    bundle_id=str(review_binding.child_result_id),
                )
                result = result_bundle.bundle
                preview = build_claim_direction_result_researcher_decision(
                    result_bundle=result_bundle,
                    action=str(researcher_decision["action"]),
                    accepted_for_appraisal_entry_preparation=[str(item) for item in accepted],
                    researcher_id=str(researcher_decision["researcher_id"]),
                    decision_reason=str(researcher_decision["decision_reason"]),
                    confirmations={
                        str(key): value
                        for key, value in researcher_decision["confirmations"].items()
                    },
                    decided_at_utc="2000-01-01T00:00:00+00:00",
                )
                action_payload = dict(preview)
                for field_name in (
                    "schema_version",
                    "claim_direction_result_decision_id",
                    "decision_sha256",
                    "decided_at_utc",
                ):
                    action_payload.pop(field_name)
                existing_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_RESULT)
                if existing_binding is not None:
                    intent = self._source_intent(state, existing_binding)
                    expected = build_claim_direction_result_researcher_decision(
                        result_bundle=result_bundle,
                        action=str(preview["action"]),
                        accepted_for_appraisal_entry_preparation=list(
                            preview["accepted_for_appraisal_entry_preparation"]
                        ),
                        researcher_id=str(preview["researcher_id"]),
                        decision_reason=str(preview["decision_reason"]),
                        confirmations=dict(preview["confirmations"]),
                        decided_at_utc=intent.occurred_at_utc,
                    )
                    stored = self._claim_direction_results.load_decision(
                        result_bundle=result_bundle,
                        decision_id=str(expected["claim_direction_result_decision_id"]),
                    )
                    if (
                        stored.decision != expected
                        or existing_binding.child_result_id
                        != expected["claim_direction_result_decision_id"]
                        or existing_binding.child_artifact != stored.decision_artifact
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction result decision replay drifted"
                        )
                    return saved_projection(state)
                workflow_ids_sha256 = hashlib.sha256(
                    canonical_json_bytes(
                        result["inner_direction_workflow_ids"],
                        error_type=ResearchTaskCoordinatorActionError,
                        error_message=("Claim Direction workflow IDs are not canonical JSON"),
                    )
                ).hexdigest()
                intent = transaction.append_action_intent(
                    action_type=ControlAction.DECIDE_CLAIM_DIRECTION_RESULT,
                    payload_sha256=_payload_sha256(action_payload),
                    expected_action=ControlAction.DECIDE_CLAIM_DIRECTION_RESULT,
                    execution_mode="CLAIM_DIRECTION_RUNTIME",
                    claim_direction_entry_id=result["claim_direction_entry_id"],
                    claim_direction_access_decision_id=result["claim_direction_access_decision_id"],
                    claim_direction_attempt_id=result["claim_direction_attempt_id"],
                    claim_direction_execution_release_sha256=result[
                        "claim_direction_execution_release_sha256"
                    ],
                    claim_direction_inner_workflow_ids_sha256=workflow_ids_sha256,
                    claim_direction_proposal_bundle_id=result["claim_direction_proposal_bundle_id"],
                    claim_direction_result_bundle_id=result["claim_direction_result_bundle_id"],
                    claim_direction_batch_digest=result["batch_digest"],
                )
                decision = build_claim_direction_result_researcher_decision(
                    result_bundle=result_bundle,
                    action=str(preview["action"]),
                    accepted_for_appraisal_entry_preparation=list(
                        preview["accepted_for_appraisal_entry_preparation"]
                    ),
                    researcher_id=str(preview["researcher_id"]),
                    decision_reason=str(preview["decision_reason"]),
                    confirmations=dict(preview["confirmations"]),
                    decided_at_utc=intent.occurred_at_utc,
                )
                stored = self._claim_direction_results.persist_decision(
                    result_bundle=result_bundle,
                    decision=decision,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="claim_direction_result_researcher_decision",
                    child_result_id=str(decision["claim_direction_result_decision_id"]),
                    child_artifact=stored.decision_artifact,
                )
                return saved_projection(transaction.state())
        except (
            ManagedClaimDirectionResultError,
            ResearchTaskControlStoreError,
            OSError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_claim_direction_attempt_failure(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        failure_report: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Hard-block one unrecoverable M4k Host action without a success receipt."""

        required = {"failure_class", "failure_reason", "confirmation"}
        if (
            set(failure_report) != required
            or not isinstance(failure_report.get("confirmation"), Mapping)
            or set(failure_report["confirmation"]) != set(CLAIM_DIRECTION_FAILURE_CONFIRMATIONS)
        ):
            raise ResearchTaskCoordinatorActionError(
                "Claim Direction failure report has invalid fields"
            )
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                existing = [
                    event
                    for event in state.events
                    if event.event_kind is ControlEventKind.ACTION_BINDING
                    and event.child_result_type == "claim_direction_attempt_failure_terminal"
                ]
                if len(existing) > 1:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction task has multiple hard-block terminals"
                    )
                if existing:
                    terminal = self._load_bound_claim_direction_failure(
                        state=state,
                        binding=existing[0],
                    )
                    if (
                        terminal["failure_class"] != failure_report["failure_class"]
                        or terminal["failure_reason"]
                        != " ".join(str(failure_report["failure_reason"]).split())
                        or terminal["confirmation"]
                        != {key: True for key in CLAIM_DIRECTION_FAILURE_CONFIRMATIONS}
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Claim Direction failure replay differs from terminal"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "9.0.0"
                    or intent.action_type
                    not in {
                        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                    }
                    or state.control_revision != expected_control_revision
                    or intent.action_key_sha256 != expected_action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction hard-block authority is stale"
                    )
                request, request_artifact = self._load_claim_direction_host_request(
                    state=state,
                    intent=intent,
                )
                entry_binding = self._bindings_by_action(state).get(
                    ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY
                )
                if entry_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Claim Direction hard-block lacks its entry"
                    )
                entry_bundle = self._claim_direction_entries.load(
                    task_id=task_id,
                    entry_id=str(entry_binding.child_result_id),
                )
                rejections = self._claim_direction_rejected_attempt_chain(
                    request=request,
                    request_artifact=request_artifact,
                )
                terminal = build_claim_direction_failure_terminal(
                    source_action_intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                    inner_direction_workflow_ids=entry_bundle.entry["inner_direction_workflow_ids"],
                    rejected_attempts=rejections,
                    failure_class=str(failure_report["failure_class"]),
                    failure_reason=str(failure_report["failure_reason"]),
                    confirmation={
                        str(key): value for key, value in failure_report["confirmation"].items()
                    },
                    recorded_at_utc=_runtime_timestamp(self._now),
                )
                stored = self._claim_direction_failure_terminals.persist(
                    terminal=terminal,
                    source_action_intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                    inner_direction_workflow_ids=entry_bundle.entry["inner_direction_workflow_ids"],
                    rejected_attempts=rejections,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="claim_direction_attempt_failure_terminal",
                    child_result_id=str(terminal["claim_direction_failure_terminal_id"]),
                    child_artifact=stored.terminal_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ClaimDirectionAttemptError,
            ClaimDirectionFailureTerminalError,
            ManagedClaimDirectionError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def record_research_task_explicit_claim_attempt_failure(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        failure_report: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Hard-block a pending M4j Host action without a fake receipt."""

        required = {"failure_class", "failure_reason", "confirmation"}
        if set(failure_report) != required or not isinstance(
            failure_report.get("confirmation"), Mapping
        ):
            raise ResearchTaskCoordinatorActionError(
                "Explicit Claim failure report has invalid fields"
            )
        confirmation = failure_report["confirmation"]
        assert isinstance(confirmation, Mapping)
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                if state.control_revision != expected_control_revision or not re.fullmatch(
                    r"[0-9a-f]{64}", expected_action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim hard-block authority is stale"
                    )
                existing = [
                    event
                    for event in state.events
                    if event.event_kind is ControlEventKind.ACTION_BINDING
                    and event.child_result_type == "explicit_claim_attempt_failure_terminal"
                ]
                if len(existing) > 1:
                    raise ResearchTaskCoordinatorActionError(
                        "Explicit Claim task has multiple hard-block terminals"
                    )
                if existing:
                    binding = existing[0]
                    intent = self._source_intent(state, binding)
                    request, request_artifact = self._load_explicit_claim_host_request(
                        state=state,
                        intent=intent,
                    )
                    stored = self._explicit_claim_failure_terminals.load(
                        source_action_intent=intent,
                        request=request,
                        request_artifact=request_artifact,
                    )
                    expected = build_explicit_claim_failure_terminal(
                        source_action_intent=intent,
                        request=request,
                        request_artifact=request_artifact,
                        failure_class=str(failure_report["failure_class"]),
                        failure_reason=str(failure_report["failure_reason"]),
                        confirmation={str(key): value for key, value in confirmation.items()},
                        recorded_at_utc=str(stored.terminal["recorded_at_utc"]),
                    )
                    if (
                        stored.terminal != expected
                        or binding.child_artifact != stored.terminal_artifact
                        or binding.model_action_receipt_artifact is not None
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Existing Explicit Claim hard block differs"
                        )
                    return self._project_state(state)
                intent = state.pending_action_intent
                if (
                    intent is None
                    or intent.schema_version != "8.0.0"
                    or intent.action_type
                    not in {
                        ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                    }
                    or intent.action_key_sha256 != expected_action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "A matching pending Explicit Claim Host action is required"
                    )
                request, request_artifact = self._load_explicit_claim_host_request(
                    state=state,
                    intent=intent,
                )
                terminal = build_explicit_claim_failure_terminal(
                    source_action_intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                    failure_class=str(failure_report["failure_class"]),
                    failure_reason=str(failure_report["failure_reason"]),
                    confirmation={str(key): value for key, value in confirmation.items()},
                    recorded_at_utc=_runtime_timestamp(self._now),
                )
                stored = self._explicit_claim_failure_terminals.persist(
                    terminal=terminal,
                    source_action_intent=intent,
                    request=request,
                    request_artifact=request_artifact,
                )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="explicit_claim_attempt_failure_terminal",
                    child_result_id=str(terminal["explicit_claim_failure_terminal_id"]),
                    child_artifact=stored.terminal_artifact,
                )
                return self._project_state(transaction.state())
        except (
            ExplicitClaimFailureTerminalError,
            ModelActionHandoffError,
            ResearchTaskControlStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _advance_evidence_network_attempt(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str | None,
        expected_execution_release_sha256: str | None,
        recovery_decision: Mapping[str, Any] | None,
        initial_execution: bool,
    ) -> dict[str, Any]:
        try:
            with self._control.transaction(
                task_id,
                blocking=False,
                unavailable_lock_message="ACTION_IN_PROGRESS",
            ) as transaction:
                state = transaction.state()
                bindings = self._bindings_by_action(state)
                completed_binding = bindings.get(ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION)
                if completed_binding is not None:
                    intent = self._source_intent(state, completed_binding)
                    if (
                        expected_action_key_sha256 is not None
                        and intent.action_key_sha256 != expected_action_key_sha256
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Completed network action differs from this replay"
                        )
                    if (
                        expected_execution_release_sha256 is not None
                        and intent.evidence_execution_release_sha256
                        != expected_execution_release_sha256
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Completed network release differs from this replay"
                        )
                    return self._project_state(state)
                entry_binding = bindings.get(ControlAction.AUTHOR_EVIDENCE_ENTRY)
                decision_binding = bindings.get(ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS)
                if entry_binding is None or decision_binding is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Evidence network execution requires a bound approval"
                    )
                entry = self._load_evidence_entry(state, entry_binding)
                decision_bundle = self._evidence_network_decisions.load(
                    task_id=task_id,
                    evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
                )
                if (
                    decision_bundle.decision.action.value != "APPROVE"
                    or decision_binding.child_result_id != decision_bundle.decision.decision_id
                    or decision_binding.child_artifact != decision_bundle.decision_artifact
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Evidence network execution lacks an exact APPROVE decision"
                    )
                release_bundle = self._ensure_evidence_network_release(
                    state=state,
                    entry=entry,
                    decision_bundle=decision_bundle,
                    decision_binding=decision_binding,
                )
                release = release_bundle.release
                if release.release_status != "READY_FOR_NETWORK_EXECUTION":
                    raise ResearchTaskCoordinatorActionError(
                        "Evidence network release is blocked: " + ", ".join(release.blocker_codes)
                    )
                if (
                    expected_execution_release_sha256 is not None
                    and release.release_sha256 != expected_execution_release_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Execution release SHA-256 differs from the approved packet"
                    )
                attempt_id = derive_evidence_network_attempt_id(release_bundle)
                payload_sha256 = _payload_sha256(
                    {
                        "schema_version": "0.1.0",
                        "task_id": task_id,
                        "control_session_id": state.session.control_session_id,
                        "evidence_entry_bundle_id": entry.evidence_entry_bundle_id,
                        "evidence_network_decision_id": (decision_bundle.decision.decision_id),
                        "evidence_execution_release_sha256": (release.release_sha256),
                        "evidence_network_attempt_id": attempt_id,
                        "evidence_attempt_generation": 1,
                    }
                )
                pending = state.pending_action_intent
                if pending is None:
                    if not initial_execution:
                        raise ResearchTaskCoordinatorActionError(
                            "No Evidence network execution intent is pending"
                        )
                    if state.control_revision != expected_control_revision:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                else:
                    if (
                        pending.schema_version != "6.0.0"
                        or pending.action_type is not ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION
                        or pending.action_key_sha256 is None
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "A different control action is pending"
                        )
                    if expected_control_revision not in {
                        state.control_revision,
                        state.control_revision - 1,
                    }:
                        raise ResearchTaskCoordinatorActionError("Control revision is stale")
                    if (
                        expected_action_key_sha256 is not None
                        and pending.action_key_sha256 != expected_action_key_sha256
                    ):
                        raise ResearchTaskCoordinatorActionError(
                            "Pending Evidence attempt action key differs"
                        )
                intent = transaction.append_action_intent(
                    action_type=ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
                    payload_sha256=payload_sha256,
                    expected_action=(ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION),
                    execution_mode="EVIDENCE_NETWORK",
                    evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
                    evidence_network_decision_id=(decision_bundle.decision.decision_id),
                    evidence_network_attempt_id=attempt_id,
                    evidence_attempt_generation=1,
                    evidence_execution_release_sha256=release.release_sha256,
                )
                if (
                    expected_action_key_sha256 is not None
                    and intent.action_key_sha256 != expected_action_key_sha256
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Evidence attempt action key differs after replay"
                    )
                context = build_evidence_network_attempt_context(
                    release_bundle=release_bundle,
                    source_action_intent_event_id=intent.event_id,
                    source_action_key_sha256=str(intent.action_key_sha256),
                    started_at_utc=intent.occurred_at_utc,
                )
                if context.attempt_id != attempt_id:
                    raise ResearchTaskCoordinatorActionError(
                        "Precomputed attempt ID changed after control intent"
                    )
                attempt = self._evidence_network_attempts.start(context)
                normalized_recovery: dict[str, str] | None = None
                if recovery_decision is not None:
                    if set(recovery_decision) != {
                        "operator_id",
                        "decision_reason",
                    }:
                        raise ResearchTaskCoordinatorActionError(
                            "Recovery decision has invalid fields"
                        )
                    normalized_recovery = {
                        "operator_id": str(recovery_decision["operator_id"]),
                        "decision_reason": str(recovery_decision["decision_reason"]),
                    }
                if attempt.terminal is None:
                    with self._evidence_network_adapter_factory(
                        runs_root=self._runs_root,
                        release_bundle=release_bundle,
                    ) as adapter:
                        executor = EvidenceNetworkExecutor(
                            runs_root=self._runs_root,
                            adapter=adapter,
                            now=lambda: self._now().astimezone(UTC).isoformat(),
                        )
                        result = executor.advance(
                            release_bundle=release_bundle,
                            context=context,
                        )
                        if (
                            result.state is EvidenceNetworkAdvanceState.NETWORK_OUTCOME_UNKNOWN
                            and normalized_recovery is not None
                        ):
                            head = result.attempt.events[-1]
                            if (
                                head.operation_kind is None
                                or head.generation is None
                                or head.operation_request_sha256 is None
                            ):
                                raise ResearchTaskCoordinatorActionError(
                                    "Recovery decision requires one unresolved request"
                                )
                            self._evidence_network_attempts.authorize_repeat(
                                context=context,
                                operation_kind=head.operation_kind,
                                source_generation=head.generation,
                                operation_request_sha256=(head.operation_request_sha256),
                                operator_id=normalized_recovery["operator_id"],
                                decision_reason=normalized_recovery["decision_reason"],
                                authorized_at_utc=(self._now().astimezone(UTC).isoformat()),
                            )
                            result = executor.advance(
                                release_bundle=release_bundle,
                                context=context,
                            )
                    if result.state is (EvidenceNetworkAdvanceState.NETWORK_OUTCOME_UNKNOWN):
                        return self._project_state(transaction.state())
                    attempt = result.attempt
                terminal = attempt.terminal
                terminal_artifact = attempt.terminal_artifact
                if terminal is None or terminal_artifact is None:
                    raise ResearchTaskCoordinatorActionError(
                        "Evidence network execution ended without a terminal Artifact"
                    )
                transaction.append_action_binding(
                    source_action_intent_event_id=intent.event_id,
                    child_result_type="evidence_network_terminal",
                    child_result_id=terminal.terminal_id,
                    child_artifact=terminal_artifact,
                )
                return self._project_state(transaction.state())
        except (
            EvidenceEntryBundleStoreError,
            EvidenceNetworkAttemptError,
            EvidenceNetworkDecisionError,
            EvidenceNetworkExecutionError,
            EvidenceNetworkReleaseError,
            EvidenceConfigurationError,
            ResearchTaskControlStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _ensure_evidence_network_release(
        self,
        *,
        state: ControlState,
        entry: Any,
        decision_bundle: Any,
        decision_binding: ControlEvent,
    ) -> EvidenceNetworkReleaseBundle:
        release = self._build_current_evidence_network_release(
            state=state,
            entry=entry,
            decision_bundle=decision_bundle,
            decision_binding=decision_binding,
        )
        return self._evidence_network_releases.persist(release)

    def _build_current_evidence_network_release(
        self,
        *,
        state: ControlState,
        entry: Any,
        decision_bundle: Any,
        decision_binding: ControlEvent,
    ) -> Any:
        credentials = dict(self._evidence_network_credential_status())
        if set(credentials) != {
            "contact_email_configured",
            "api_key_configured",
        } or any(type(value) is not bool for value in credentials.values()):
            raise ResearchTaskCoordinatorActionError(
                "NCBI credential preflight returned invalid fields"
            )
        release = build_evidence_network_execution_release(
            entry=entry,
            decision_bundle=decision_bundle,
            source_control_revision=decision_binding.control_revision,
            source_control_event_sha256=control_event_sha256(decision_binding),
            contact_email_configured=credentials["contact_email_configured"],
            api_key_configured=credentials["api_key_configured"],
            capability_registry=self._capability_registry,
            evidence_runtime_registry=self._evidence_runtime_registry,
            enable_query_semantic_gate=True,
            maximum_total_count_for_citation=(
                int(entry.candidate.retmax)
                if state.session.coordinator_contract_version in M5_COORDINATOR_CONTRACT_VERSIONS
                else None
            ),
        )
        if release.control_session_id != state.session.control_session_id:
            raise ResearchTaskCoordinatorActionError(
                "Evidence network release belongs to another control session"
            )
        return release

    @staticmethod
    def _source_intent(state: ControlState, binding: ControlEvent) -> ControlEvent:
        matches = tuple(
            event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_INTENT
            and event.event_id == binding.source_action_intent_event_id
        )
        if len(matches) != 1:
            raise ResearchTaskCoordinatorActionError(
                "Control binding lacks one exact source intent"
            )
        return matches[0]

    def _verify_current_relevance_runtime_identity(
        self,
        entry_bundle: RelevanceScreeningEntryBundle,
    ) -> None:
        """Fail closed when an approved task no longer matches live M4i code."""

        entry = entry_bundle.entry
        registration = self._relevance_runtime_registry.registration
        matches = tuple(
            descriptor
            for descriptor in self._capability_registry.capabilities()
            if descriptor.capability_id == registration.capability_id
            and descriptor.version == registration.capability_version
        )
        if len(matches) != 1:
            raise RelevanceRuntimeRegistryError(
                "Current Relevance Capability descriptor is not unique"
            )
        descriptor = matches[0]
        current_registration = asdict(registration)
        current_descriptor_snapshot = capability_descriptor_snapshot(descriptor)
        if (
            entry.relevance_runtime_registry_sha256
            != self._relevance_runtime_registry.registry_sha256
            or _payload_sha256(entry.relevance_runtime_registration)
            != _payload_sha256(current_registration)
            or entry.capability_descriptor_sha256 != capability_descriptor_sha256(descriptor)
            or _payload_sha256(entry.capability_descriptor_snapshot)
            != _payload_sha256(current_descriptor_snapshot)
            or entry.proposal_prompt_version != registration.proposal_prompt_version
            or entry.blind_review_prompt_version != registration.blind_review_prompt_version
            or entry.review_mapper_name != registration.review_mapper_name
            or entry.review_mapper_version != registration.review_mapper_version
            or entry.review_mapper_truth_table_sha256
            != registration.review_mapper_truth_table_sha256
        ):
            raise RelevanceRuntimeRegistryError(
                "RELEVANCE_RUNTIME_IDENTITY_DRIFT_REQUIRES_NEW_TASK"
            )

    def advance(
        self,
        *,
        task_id: str,
        expected_control_revision: int,
        action_type: ControlAction | str,
        provider_config: OpenAIProviderConfig | None = None,
        researcher_decision: Mapping[str, Any] | None = None,
        operator_reason: str | None = None,
        retry_decision: Mapping[str, Any] | None = None,
        review_payload: Mapping[str, Any] | None = None,
        expected_action_key_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Perform or recover exactly one coordinator action."""

        try:
            action = ControlAction(action_type)
        except ValueError as error:
            raise ResearchTaskCoordinatorActionError("Unsupported coordinator action") from error
        if action is ControlAction.AUTHOR_EVIDENCE_ENTRY:
            raise ResearchTaskCoordinatorActionError(
                "AUTHOR_EVIDENCE_ENTRY requires prepare_research_task_evidence_entry "
                "and adopt_research_task_evidence_entry"
            )
        if action in M5_F2_MODEL_ACTIONS | M5_F4_MODEL_ACTIONS:
            raise ResearchTaskCoordinatorActionError(
                f"{action.value} requires prepare_research_task_model_action "
                "and adopt_research_task_model_action_result"
            )
        with self._control.transaction(task_id) as transaction:
            state = transaction.state()
            if state.control_revision != expected_control_revision:
                raise ResearchTaskCoordinatorActionError("Control revision is stale")
            snapshot = self._project_state(state)
            if snapshot["next_action"] != action.value:
                raise ResearchTaskCoordinatorActionError(
                    "Requested action is not the current next action"
                )
            required_permission = (
                "control_resume_interrupted_action"
                if state.pending_action_intent is not None
                else (
                    M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]
                    if action in M5_F2_ACTIONS | M5_F3_ACTIONS | M5_F4_ACTIONS | M5_F5_ACTIONS
                    else {
                        ControlAction.DECOMPOSE: "control_advance_decompose",
                        ControlAction.FOCUS_SELECT: "control_advance_focus_select",
                        ControlAction.COMPILE_FOCUSED_PLAN: ("control_compile_focused_plan"),
                        ControlAction.EXECUTE_NEXT_WORK_NODE: ("control_execute_next_work_node"),
                        ControlAction.FINALIZE_WORK_NODE_REVIEW: (
                            "control_finalize_work_node_review"
                        ),
                        ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT: (
                            "control_recover_interrupted_work_node_attempt"
                        ),
                        ControlAction.DECIDE_WORK_NODE_RETRY: ("control_decide_work_node_retry"),
                        ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS: (
                            "control_bind_dependent_work_node_inputs"
                        ),
                    }[action]
                )
            )
            if not snapshot["permissions"].get(required_permission, False):
                raise ResearchTaskCoordinatorActionError(
                    "Current state does not authorize this action"
                )
            if action in M5_F2_ACTIONS:
                if any(
                    value is not None
                    for value in (
                        provider_config,
                        operator_reason,
                        retry_decision,
                        review_payload,
                    )
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "M5 F2 non-model actions accept no bootstrap or WorkNode inputs"
                    )
                if (action is ControlAction.DECIDE_DELIVERY_SCOPE_RESULT) is (
                    researcher_decision is None
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Only the M5 F2 researcher decision action accepts researcher_decision"
                    )
                return self._advance_m5_f2(
                    transaction=transaction,
                    state=state,
                    snapshot=snapshot,
                    action=action,
                    researcher_decision=researcher_decision,
                    expected_action_key_sha256=expected_action_key_sha256,
                )
            if action in M5_F3_ACTIONS:
                if any(
                    value is not None
                    for value in (
                        provider_config,
                        operator_reason,
                        retry_decision,
                        review_payload,
                    )
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "M5 F3 actions accept no bootstrap or WorkNode inputs"
                    )
                researcher_action = action in {
                    ControlAction.SELECT_COVERAGE_EPOCH,
                    ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
                }
                if researcher_action is (researcher_decision is None):
                    raise ResearchTaskCoordinatorActionError(
                        "Only M5 F3 selection and resolution actions accept researcher_decision"
                    )
                return self._advance_m5_f3(
                    transaction=transaction,
                    state=state,
                    snapshot=snapshot,
                    action=action,
                    researcher_decision=researcher_decision,
                    expected_action_key_sha256=expected_action_key_sha256,
                )
            if action in M5_F4_ACTIONS:
                if any(
                    value is not None
                    for value in (
                        provider_config,
                        operator_reason,
                        retry_decision,
                        review_payload,
                    )
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "M5 F4 actions accept no bootstrap or WorkNode inputs"
                    )
                researcher_action = action in {
                    ControlAction.DECIDE_REPORT_RESULT,
                    ControlAction.SELECT_APPROVED_REPORT,
                }
                if researcher_action is (researcher_decision is None):
                    raise ResearchTaskCoordinatorActionError(
                        "Only M5 F4 report decision and selection accept researcher_decision"
                    )
                return self._advance_m5_f4(
                    transaction=transaction,
                    state=state,
                    snapshot=snapshot,
                    action=action,
                    researcher_decision=researcher_decision,
                    expected_action_key_sha256=expected_action_key_sha256,
                )
            if action in M5_F5_ACTIONS:
                if any(
                    value is not None
                    for value in (
                        provider_config,
                        operator_reason,
                        retry_decision,
                        review_payload,
                    )
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "M5 F5 actions accept no bootstrap or WorkNode inputs"
                    )
                researcher_action = action is ControlAction.DECIDE_RESEARCH_TASK_TERMINAL
                if researcher_action is (researcher_decision is None):
                    raise ResearchTaskCoordinatorActionError(
                        "Only the M5 F5 terminal decision accepts researcher_decision"
                    )
                return self._advance_m5_f5(
                    transaction=transaction,
                    state=state,
                    action=action,
                    researcher_decision=researcher_decision,
                    expected_action_key_sha256=expected_action_key_sha256,
                )
            if action in {
                ControlAction.EXECUTE_NEXT_WORK_NODE,
                ControlAction.FINALIZE_WORK_NODE_REVIEW,
                ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
                ControlAction.DECIDE_WORK_NODE_RETRY,
                ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            }:
                if provider_config is not None or researcher_decision is not None:
                    raise ResearchTaskCoordinatorActionError(
                        "Post-bootstrap WorkNode actions do not accept bootstrap Provider or focus decisions"
                    )
                if operator_reason is not None and action not in {
                    ControlAction.EXECUTE_NEXT_WORK_NODE,
                    ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
                }:
                    raise ResearchTaskCoordinatorActionError(
                        "Operator reason is accepted only for interrupted execution recovery"
                    )
                if (
                    retry_decision is not None
                    and action is not ControlAction.DECIDE_WORK_NODE_RETRY
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Retry decision is accepted only for a failed WorkNode"
                    )
                if (
                    review_payload is not None
                    and action is not ControlAction.FINALIZE_WORK_NODE_REVIEW
                ):
                    raise ResearchTaskCoordinatorActionError(
                        "Review payload is accepted only for WorkNode scientific review"
                    )
                return self._advance_m4b(
                    transaction=transaction,
                    state=state,
                    snapshot=snapshot,
                    action=action,
                    operator_reason=operator_reason,
                    retry_decision=retry_decision,
                    review_payload=review_payload,
                    expected_action_key_sha256=expected_action_key_sha256,
                )

            if any(
                value is not None for value in (operator_reason, retry_decision, review_payload)
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Bootstrap actions do not accept M4b WorkNode inputs"
                )

            decision_payload = (
                _focused_researcher_decision_payload(researcher_decision)
                if action is ControlAction.COMPILE_FOCUSED_PLAN
                else None
            )
            if action is not ControlAction.COMPILE_FOCUSED_PLAN and researcher_decision:
                raise ResearchTaskCoordinatorActionError(
                    "Researcher decision is accepted only for focused compilation"
                )
            if action in {ControlAction.DECOMPOSE, ControlAction.FOCUS_SELECT}:
                if not isinstance(provider_config, OpenAIProviderConfig):
                    raise ResearchTaskCoordinatorActionError(
                        "Provider configuration is required for model action"
                    )
                provider_identity = _provider_config_identity(provider_config)
            else:
                if provider_config is not None:
                    raise ResearchTaskCoordinatorActionError(
                        "Focused compilation does not accept Provider configuration"
                    )
                provider_identity = None

            action_context = self._action_context(
                state,
                action=action,
                decision_payload=decision_payload,
            )
            payload_sha256 = _payload_sha256(action_context["intent_payload"])
            pending = state.pending_action_intent
            decision_recorded_at_utc = (
                pending.decision_recorded_at_utc
                if pending is not None
                else (
                    _runtime_timestamp(self._now)
                    if action is ControlAction.COMPILE_FOCUSED_PLAN
                    else None
                )
            )
            action_key, _ = self._control.action_identity(
                state=state,
                action_type=action,
                payload_sha256=payload_sha256,
                provider_config_identity_sha256=provider_identity,
                decision_recorded_at_utc=decision_recorded_at_utc,
            )
            if pending is not None and (
                pending.action_type is not action
                or pending.payload_sha256 != payload_sha256
                or pending.provider_config_identity_sha256 != provider_identity
                or pending.decision_recorded_at_utc != decision_recorded_at_utc
                or pending.action_key_sha256 != action_key
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Pending action recovery identity does not match the original intent"
                )
            if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
                raise ResearchTaskCoordinatorActionError(
                    "Expected action key does not match the normalized request"
                )
            intent = transaction.append_action_intent(
                action_type=action,
                payload_sha256=payload_sha256,
                provider_config_identity_sha256=provider_identity,
                decision_recorded_at_utc=decision_recorded_at_utc,
            )
            try:
                child = self._run_action(
                    state=transaction.state(),
                    action=action,
                    intent=intent,
                    action_context=action_context,
                    provider_config=provider_config,
                    decision_recorded_at_utc=decision_recorded_at_utc,
                )
            except (
                OpenAIDecompositionOrchestrationError,
                OpenAIFocusedPlanOrchestrationError,
                TaskDecompositionBundleStoreError,
                FocusedPlanCompilationStoreError,
                FocusedPlanError,
                ResearchPlanStoreError,
                CapabilityRegistryError,
                AnalysisWorkflowRegistryError,
            ) as error:
                return self._blocked(
                    transaction.state(),
                    source=type(error).__name__,
                    code="COORDINATOR_ACTION_FAILED",
                    effect="The exact action did not produce a bindable child result.",
                    detail=str(error),
                )
            except Exception as error:  # noqa: BLE001 - fail-closed product boundary
                return self._blocked(
                    transaction.state(),
                    source=type(error).__name__,
                    code="UNEXPECTED_COORDINATOR_ACTION_FAILURE",
                    effect=(
                        "The exact action stopped after its intent was persisted; "
                        "all downstream actions require engineering review or exact recovery."
                    ),
                    detail=None,
                )
            if child.get("stopped_status") is not None:
                return self._blocked(
                    transaction.state(),
                    source=str(child["source"]),
                    code=str(child["stopped_status"]),
                    effect="The exact child action stopped without an approved result.",
                    detail=str(child.get("instructions") or ""),
                )
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type=str(child["child_result_type"]),
                child_result_id=str(child["child_result_id"]),
                child_artifact=child["child_artifact"],
            )
            return self._project_state(transaction.state())

    def _advance_m5_f2(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        action: ControlAction,
        researcher_decision: Mapping[str, Any] | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        bindings = self._m5_active_bindings(state)
        replan_context = self._m5_active_replan_context(state)
        task_completion_route = "REPLAN" if replan_context is not None else "NORMAL"
        replan_decision_id = (
            str(replan_context["decision_id"]) if replan_context is not None else None
        )
        contract_binding = (
            bindings.get(ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL)
            or bindings.get(ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL)
        )
        review_packet_binding = bindings.get(ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW)
        review_binding = bindings.get(ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW)

        if action is ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING:
            # Only focused authoring consumes a focused compilation. The shared
            # review/decision stages consume their exact contract/review chain;
            # requiring a focused source there excludes the Evidence route.
            focused_binding = self._bindings_by_action(state).get(
                ControlAction.COMPILE_FOCUSED_PLAN
            )
            if focused_binding is None or focused_binding.child_result_id is None:
                raise ResearchTaskCoordinatorActionError(
                    "M5 F2 requires one bound focused-plan compilation"
                )
            focused_plan_compilation_id = str(focused_binding.child_result_id)
            context = {
                "action_type": action.value,
                "focused_plan_compilation_artifact": focused_binding.child_artifact,
                "focused_plan_compilation_id": focused_plan_compilation_id,
                "task_id": state.session.task_id,
            }
            identities = {
                "focused_plan_compilation_id": focused_plan_compilation_id,
                "delivery_scope_contract_id": (
                    str(replan_context["delivery_scope_contract_id"])
                    if replan_context is not None
                    else None
                ),
            }
            decision_time = None
        elif action is ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW:
            if contract_binding is None or contract_binding.child_result_id is None:
                raise ResearchTaskCoordinatorActionError(
                    "Delivery-scope review preparation lacks its contract binding"
                )
            context = {
                "action_type": action.value,
                "delivery_scope_contract_artifact": contract_binding.child_artifact,
                "delivery_scope_contract_id": contract_binding.child_result_id,
                "task_id": state.session.task_id,
            }
            identities = {
                "delivery_scope_contract_id": str(contract_binding.child_result_id),
            }
            decision_time = None
        elif action is ControlAction.DECIDE_DELIVERY_SCOPE_RESULT:
            if (
                contract_binding is None
                or contract_binding.child_result_id is None
                or review_packet_binding is None
                or review_packet_binding.child_result_id is None
                or review_binding is None
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Delivery-scope decision lacks its exact contract and review chain"
                )
            decision = dict(researcher_decision or {})
            context = {
                "action_type": action.value,
                "delivery_scope_contract_id": contract_binding.child_result_id,
                "delivery_scope_approval_workflow_id": (review_packet_binding.child_result_id),
                "independent_review_artifact": review_binding.child_artifact,
                "researcher_decision": decision,
                "task_id": state.session.task_id,
            }
            identities = {
                "delivery_scope_contract_id": str(contract_binding.child_result_id),
                "delivery_scope_approval_workflow_id": str(review_packet_binding.child_result_id),
            }
            decision_time = (
                state.pending_action_intent.decision_recorded_at_utc
                if state.pending_action_intent is not None
                else _runtime_timestamp(self._now)
            )
        else:
            raise ResearchTaskCoordinatorActionError("M5 F2 runtime action is unsupported")

        payload_sha256 = _payload_sha256(context)
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=action,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=decision_time,
            execution_mode="TASK_COMPLETION_RUNTIME",
            task_completion_route=task_completion_route,
            task_completion_replan_decision_id=replan_decision_id,
            focused_plan_compilation_id=identities.get("focused_plan_compilation_id"),
            delivery_scope_contract_id=identities.get("delivery_scope_contract_id"),
            delivery_scope_approval_workflow_id=identities.get(
                "delivery_scope_approval_workflow_id"
            ),
        )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match the normalized M5 F2 request"
            )
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=payload_sha256,
            decision_recorded_at_utc=decision_time,
            expected_action=action,
            execution_mode="TASK_COMPLETION_RUNTIME",
            task_completion_route=task_completion_route,
            focused_plan_compilation_id=identities.get("focused_plan_compilation_id"),
            delivery_scope_contract_id=identities.get("delivery_scope_contract_id"),
            delivery_scope_approval_workflow_id=identities.get(
                "delivery_scope_approval_workflow_id"
            ),
            task_completion_replan_decision_id=replan_decision_id,
        )
        try:
            if action is ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING:
                bundle, _ = self._m5_focused_scope.prepare_authoring(
                    task_id=state.session.task_id,
                    focused_plan_compilation_id=focused_plan_compilation_id,
                    replan_context=replan_context,
                )
                child_result_type = "focused_delivery_scope_authoring_packet"
                child_result_id = bundle.packet_id
                child_artifact = bundle.artifact
            elif action is ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW:
                prepared = self._delivery_scope_approval.prepare(
                    task_id=state.session.task_id,
                    delivery_scope_contract_id=str(contract_binding.child_result_id),
                )
                workflow_id = str(prepared["workflow_id"])
                child_result_type = "delivery_scope_approval_packet"
                child_result_id = workflow_id
                child_artifact = self._delivery_scope_approval_store.reference(
                    self._delivery_scope_approval_store.stage_path(
                        task_id=state.session.task_id,
                        workflow_id=workflow_id,
                        artifact_type="research_task_delivery_scope_approval_packet",
                    ),
                    artifact_type="research_task_delivery_scope_approval_packet",
                )
            else:
                assert review_packet_binding is not None
                terminal = self._delivery_scope_approval.confirm_researcher_decision(
                    task_id=state.session.task_id,
                    workflow_id=str(review_packet_binding.child_result_id),
                    researcher_decision=dict(researcher_decision or {}),
                )
                approval_id = str(terminal["approval_id"])
                workflow_id = str(review_packet_binding.child_result_id)
                child_result_type = "delivery_scope_approval_manifest"
                child_result_id = approval_id
                child_artifact = self._delivery_scope_approval_store.reference(
                    self._delivery_scope_approval_store.workflow_directory(
                        state.session.task_id,
                        workflow_id,
                    )
                    / "final"
                    / approval_id
                    / "delivery_scope_approval_manifest.json",
                    artifact_type="research_task_delivery_scope_approval_manifest",
                )
        except (
            TaskCompletionActionError,
            DeliveryScopeApprovalError,
            DeliveryScopeContractStoreError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=child_artifact,
        )
        return self._project_state(transaction.state())

    def _advance_m5_f3(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        action: ControlAction,
        researcher_decision: Mapping[str, Any] | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        del snapshot
        sources = self._m5_f3_delivery_sources(state)
        delegated = self._completion.discover(task_id=state.session.task_id)
        bindings = self._m5_active_bindings(state)
        pending = state.pending_action_intent
        route = "NORMAL"
        selection_id: str | None = None
        coverage_epoch_id: str | None = None
        coverage_matrix_id: str | None = None
        decision_time: str | None = None
        decision = dict(researcher_decision or {})

        if action is ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH:
            if (
                pending is None
                and delegated.get("next_action") != "CAPTURE_EXECUTION_COVERAGE_EPOCH"
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Coverage capture no longer matches the verified E2o frontier"
                )
            context = {"action_type": action.value, **sources}
        elif action is ControlAction.SELECT_COVERAGE_EPOCH:
            candidate_ids = sorted(str(item) for item in delegated.get("candidate_ids", ()))
            selected_id = str(decision.get("selected_coverage_epoch_id", ""))
            if (
                delegated.get("next_action") != "SELECT_COVERAGE_EPOCH"
                or len(candidate_ids) < 2
                or selected_id not in candidate_ids
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Coverage selection must name one exact current candidate epoch"
                )
            selected = self._coverage_epochs.verify_current(
                task_id=state.session.task_id,
                coverage_epoch_id=selected_id,
            )
            route = "AMBIGUITY_SELECTION"
            coverage_epoch_id = selected_id
            decision_time = (
                state.pending_action_intent.decision_recorded_at_utc
                if state.pending_action_intent is not None
                else _runtime_timestamp(self._now)
            )
            context = {
                "action_type": action.value,
                "candidate_coverage_epoch_ids": candidate_ids,
                "researcher_decision": decision,
                "selected_coverage_epoch_artifact": selected.epoch_artifact,
                **sources,
            }
        elif action is ControlAction.ADJUDICATE_EXECUTION_COVERAGE:
            selection_binding = bindings.get(ControlAction.SELECT_COVERAGE_EPOCH)
            if pending is not None:
                coverage_epoch_id = str(pending.coverage_epoch_id)
                route = str(pending.task_completion_route)
                selection_id = pending.task_completion_selection_id
            elif selection_binding is not None:
                selection = self._m5_decisions.load_coverage_epoch_selection(
                    task_id=state.session.task_id,
                    selection_id=str(selection_binding.child_result_id),
                )
                if selection.artifact != selection_binding.child_artifact:
                    raise ResearchTaskCoordinatorActionError(
                        "Coverage selection binding differs from its immutable Store"
                    )
                current_ids = sorted(
                    bundle.coverage_epoch_id
                    for bundle in self._coverage_epochs.current_for_contract(
                        task_id=state.session.task_id,
                        delivery_scope_contract_id=str(sources["delivery_scope_contract_id"]),
                    )
                )
                if current_ids != selection.selection["candidate_coverage_epoch_ids"]:
                    raise ResearchTaskCoordinatorActionError(
                        "Coverage candidate inventory changed after researcher selection"
                    )
                route = "AMBIGUITY_SELECTION"
                selection_id = selection.selection_id
                coverage_epoch_id = str(selection.selection["selected_coverage_epoch_id"])
            else:
                epoch_state = delegated.get("coverage_epoch")
                if delegated.get(
                    "next_action"
                ) != "ADJUDICATE_EXECUTION_COVERAGE" or not isinstance(epoch_state, Mapping):
                    raise ResearchTaskCoordinatorActionError(
                        "Coverage adjudication lacks one exact current epoch"
                    )
                coverage_epoch_id = str(epoch_state.get("coverage_epoch_id", ""))
            epoch = self._coverage_epochs.verify_current(
                task_id=state.session.task_id,
                coverage_epoch_id=coverage_epoch_id,
            )
            context = {
                "action_type": action.value,
                "coverage_epoch_id": coverage_epoch_id,
                "coverage_epoch_artifact": epoch.epoch_artifact,
                "coverage_epoch_selection_id": selection_id,
                **sources,
            }
        elif action is ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION:
            matrix_state = delegated.get("coverage_matrix")
            epoch_state = delegated.get("coverage_epoch")
            if (
                delegated.get("status") != "REPLAN_REQUIRED"
                or not isinstance(matrix_state, Mapping)
                or not isinstance(epoch_state, Mapping)
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Execution resolution requires one current REPLAN_REQUIRED matrix"
                )
            coverage_epoch_id = str(epoch_state.get("coverage_epoch_id", ""))
            coverage_matrix_id = str(matrix_state.get("coverage_matrix_id", ""))
            epoch = self._coverage_epochs.verify_current(
                task_id=state.session.task_id,
                coverage_epoch_id=coverage_epoch_id,
            )
            matrix = self._coverage_matrices.verify_current(
                task_id=state.session.task_id,
                coverage_matrix_id=coverage_matrix_id,
            )
            selected_action = str(decision.get("action", ""))
            if selected_action == "CONTINUE_EXISTING_EXECUTION":
                self._require_existing_execution_frontier(state)
            route = "REPLAN"
            decision_time = (
                state.pending_action_intent.decision_recorded_at_utc
                if state.pending_action_intent is not None
                else _runtime_timestamp(self._now)
            )
            context = {
                "action_type": action.value,
                "coverage_epoch_artifact": epoch.epoch_artifact,
                "coverage_matrix_artifact": matrix.matrix_artifact,
                "researcher_decision": decision,
                **sources,
            }
        else:
            raise ResearchTaskCoordinatorActionError("M5 F3 action is unsupported")

        payload_sha256 = _payload_sha256(context)
        identity_kwargs = {
            "task_completion_route": route,
            "delivery_scope_contract_id": str(sources["delivery_scope_contract_id"]),
            "coverage_epoch_id": coverage_epoch_id,
            "coverage_matrix_id": coverage_matrix_id,
            "task_completion_selection_id": selection_id,
        }
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=action,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=decision_time,
            execution_mode="TASK_COMPLETION_RUNTIME",
            **identity_kwargs,
        )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match the normalized M5 F3 request"
            )
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=payload_sha256,
            decision_recorded_at_utc=decision_time,
            expected_action=action,
            execution_mode="TASK_COMPLETION_RUNTIME",
            **identity_kwargs,
        )
        fixed_time = datetime.fromisoformat(intent.occurred_at_utc)
        try:
            if action is ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH:
                bundle = ExecutionCoverageEpochCapture(
                    self._runs_root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                    now=lambda: fixed_time,
                ).capture(
                    task_id=state.session.task_id,
                    delivery_scope_contract_id=str(sources["delivery_scope_contract_id"]),
                )
                child_result_type = "execution_coverage_epoch"
                child_result_id = bundle.coverage_epoch_id
                child_artifact = bundle.artifact_index_artifact
            elif action is ControlAction.SELECT_COVERAGE_EPOCH:
                selected = self._coverage_epochs.verify_current(
                    task_id=state.session.task_id,
                    coverage_epoch_id=str(coverage_epoch_id),
                )
                bundle = self._m5_decisions.persist_coverage_epoch_selection(
                    task_id=state.session.task_id,
                    delivery_scope_contract_id=str(sources["delivery_scope_contract_id"]),
                    candidate_coverage_epoch_ids=context["candidate_coverage_epoch_ids"],
                    selected_coverage_epoch_id=str(coverage_epoch_id),
                    selected_coverage_epoch_artifact=selected.epoch_artifact,
                    researcher_id=str(decision.get("researcher_id", "")),
                    selection_reason=str(decision.get("selection_reason", "")),
                    confirmation=(
                        dict(decision["confirmation"])
                        if isinstance(decision.get("confirmation"), Mapping)
                        else {}
                    ),
                    selected_at_utc=str(decision_time),
                )
                child_result_type = "coverage_epoch_selection"
                child_result_id = bundle.selection_id
                child_artifact = bundle.artifact
            elif action is ControlAction.ADJUDICATE_EXECUTION_COVERAGE:
                bundle = ExecutionCoverageAdjudicator(
                    self._runs_root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                    now=lambda: fixed_time,
                ).adjudicate(
                    task_id=state.session.task_id,
                    coverage_epoch_id=str(coverage_epoch_id),
                )
                child_result_type = "execution_coverage_matrix"
                child_result_id = bundle.coverage_matrix_id
                child_artifact = bundle.artifact_index_artifact
            else:
                epoch = self._coverage_epochs.verify_current(
                    task_id=state.session.task_id,
                    coverage_epoch_id=str(coverage_epoch_id),
                )
                matrix = self._coverage_matrices.verify_current(
                    task_id=state.session.task_id,
                    coverage_matrix_id=str(coverage_matrix_id),
                )
                bundle = self._m5_decisions.persist_execution_resolution(
                    task_id=state.session.task_id,
                    sources={
                        **sources,
                        "coverage_epoch_id": str(coverage_epoch_id),
                        "coverage_epoch_artifact": epoch.epoch_artifact,
                        "coverage_matrix_id": str(coverage_matrix_id),
                        "coverage_matrix_artifact": matrix.matrix_artifact,
                    },
                    action=str(decision.get("action", "")),
                    researcher_id=str(decision.get("researcher_id", "")),
                    decision_reason=str(decision.get("decision_reason", "")),
                    confirmation=(
                        dict(decision["confirmation"])
                        if isinstance(decision.get("confirmation"), Mapping)
                        else {}
                    ),
                    decided_at_utc=str(decision_time),
                )
                child_result_type = "execution_resolution_decision"
                child_result_id = bundle.decision_id
                child_artifact = bundle.artifact
        except (
            TaskCompletionDecisionError,
            ExecutionCoverageEpochError,
            ExecutionCoverageAdjudicationError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=child_artifact,
        )
        return self._project_state(transaction.state())

    def _advance_m5_f4(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        action: ControlAction,
        researcher_decision: Mapping[str, Any] | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        del snapshot
        sources, delegated = self._m5_f4_sources(state)
        bindings = self._m5_active_report_bindings(state)
        pending = state.pending_action_intent
        decision = dict(researcher_decision or {})
        decision_time: str | None = None
        report_writing_packet_id: str | None = None
        report_workflow_id: str | None = None
        approved_report_result_id: str | None = None
        route = "NORMAL"

        if action is ControlAction.CAPTURE_REPORT_WRITING_INPUTS:
            if pending is None and delegated.get("next_action") != "CAPTURE_REPORT_WRITING_INPUTS":
                raise ResearchTaskCoordinatorActionError(
                    "Report-writing capture no longer matches the verified E2p frontier"
                )
            context = {"action_type": action.value, **sources}
        elif action is ControlAction.DECIDE_REPORT_RESULT:
            capture = bindings.get(ControlAction.CAPTURE_REPORT_WRITING_INPUTS)
            proposal = bindings.get(ControlAction.SUBMIT_REPORT_PROPOSAL)
            review = bindings.get(ControlAction.FINALIZE_REPORT_REVIEW)
            if (
                capture is None
                or capture.child_result_id is None
                or proposal is None
                or proposal.child_result_id is None
                or review is None
                or review.child_artifact is None
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Report decision lacks its exact writing packet, proposal, and review"
                )
            report_writing_packet_id = str(capture.child_result_id)
            report_workflow_id = str(proposal.child_result_id)
            decision_time = (
                pending.decision_recorded_at_utc
                if pending is not None
                else _runtime_timestamp(self._now)
            )
            context = {
                "action_type": action.value,
                "report_writing_packet_id": report_writing_packet_id,
                "report_workflow_id": report_workflow_id,
                "independent_review_artifact": review.child_artifact,
                "researcher_decision": decision,
                **sources,
            }
        elif action is ControlAction.SELECT_APPROVED_REPORT:
            if pending is None and delegated.get("next_action") != "SELECT_APPROVED_REPORT":
                raise ResearchTaskCoordinatorActionError(
                    "Approved-report selection no longer matches the verified E2p frontier"
                )
            approved = tuple(
                manifest
                for manifest in self._report_workflow_store.current_terminals_for_matrix(
                    task_id=state.session.task_id,
                    coverage_matrix_id=str(sources["coverage_matrix_id"]),
                )
                if manifest["status"] == "FULL_RESEARCH_TASK_REPORT_APPROVED"
            )
            candidate_by_identity = {
                (str(item["workflow_id"]), str(item["result_id"])): item for item in approved
            }
            report_workflow_id = str(decision.get("selected_report_workflow_id", ""))
            approved_report_result_id = str(decision.get("selected_report_result_id", ""))
            selected = candidate_by_identity.get((report_workflow_id, approved_report_result_id))
            if len(candidate_by_identity) < 2 or selected is None:
                raise ResearchTaskCoordinatorActionError(
                    "Approved-report selection must name one exact current candidate"
                )
            route = "AMBIGUITY_SELECTION"
            decision_time = (
                pending.decision_recorded_at_utc
                if pending is not None
                else _runtime_timestamp(self._now)
            )
            candidate_reports = [
                {
                    "report_workflow_id": workflow_id,
                    "report_result_id": result_id,
                    "report_manifest_artifact": self._report_manifest_artifact(item),
                }
                for (workflow_id, result_id), item in sorted(candidate_by_identity.items())
            ]
            selected_artifact = self._report_manifest_artifact(selected)
            context = {
                "action_type": action.value,
                "candidate_reports": candidate_reports,
                "selected_report_manifest_artifact": selected_artifact,
                "researcher_decision": decision,
                **sources,
            }
        else:
            raise ResearchTaskCoordinatorActionError("M5 F4 runtime action is unsupported")

        payload_sha256 = _payload_sha256(context)
        identity_kwargs = {
            "task_completion_route": route,
            "delivery_scope_contract_id": str(sources["delivery_scope_contract_id"]),
            "coverage_epoch_id": str(sources["coverage_epoch_id"]),
            "coverage_matrix_id": str(sources["coverage_matrix_id"]),
            "report_writing_packet_id": report_writing_packet_id,
            "report_workflow_id": report_workflow_id,
            "approved_report_result_id": approved_report_result_id,
        }
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=action,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=decision_time,
            execution_mode="TASK_COMPLETION_RUNTIME",
            **identity_kwargs,
        )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match the normalized M5 F4 request"
            )
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=payload_sha256,
            decision_recorded_at_utc=decision_time,
            expected_action=action,
            execution_mode="TASK_COMPLETION_RUNTIME",
            **identity_kwargs,
        )
        fixed_time = datetime.fromisoformat(intent.occurred_at_utc)
        try:
            if action is ControlAction.CAPTURE_REPORT_WRITING_INPUTS:
                bundle = ResearchTaskReportWritingInputCapture(
                    self._runs_root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                    now=lambda: fixed_time,
                ).capture(
                    task_id=state.session.task_id,
                    coverage_matrix_id=str(sources["coverage_matrix_id"]),
                )
                child_result_type = "report_writing_packet"
                child_result_id = bundle.report_writing_packet_id
                child_artifact = bundle.artifact_index_artifact
            elif action is ControlAction.DECIDE_REPORT_RESULT:
                result = ResearchTaskReportWorkflow(
                    self._runs_root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                    now=lambda: fixed_time,
                ).confirm_researcher_decision(
                    task_id=state.session.task_id,
                    workflow_id=str(report_workflow_id),
                    researcher_decision=decision,
                )
                manifest = dict(result["research_task_report_manifest"])
                child_result_type = "research_task_report_result"
                child_result_id = str(manifest["result_id"])
                child_artifact = self._report_manifest_artifact(manifest)
            else:
                selected_manifest = context["selected_report_manifest_artifact"]
                bundle = self._m5_decisions.persist_approved_report_selection(
                    task_id=state.session.task_id,
                    coverage_matrix_id=str(sources["coverage_matrix_id"]),
                    candidate_reports=context["candidate_reports"],
                    selected_report_workflow_id=str(report_workflow_id),
                    selected_report_result_id=str(approved_report_result_id),
                    selected_report_manifest_artifact=selected_manifest,
                    researcher_id=str(decision.get("researcher_id", "")),
                    selection_reason=str(decision.get("selection_reason", "")),
                    confirmation=(
                        dict(decision["confirmation"])
                        if isinstance(decision.get("confirmation"), Mapping)
                        else {}
                    ),
                    selected_at_utc=str(decision_time),
                )
                child_result_type = "approved_report_selection"
                child_result_id = bundle.selection_id
                child_artifact = bundle.artifact
        except (
            TaskCompletionDecisionError,
            ResearchTaskReportSemanticError,
            ResearchTaskReportWorkflowError,
            ResearchTaskReportWritingInputError,
        ) as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=child_artifact,
        )
        return self._project_state(transaction.state())

    def _m5_f4_sources(
        self,
        state: ControlState,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        delegated = self._completion.discover(task_id=state.session.task_id)
        matrix_state = delegated.get("coverage_matrix")
        epoch_state = delegated.get("coverage_epoch")
        if not isinstance(matrix_state, Mapping) or not isinstance(epoch_state, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "M5 F4 requires one exact current E2o matrix and epoch"
            )
        matrix = self._coverage_matrices.verify_current(
            task_id=state.session.task_id,
            coverage_matrix_id=str(matrix_state.get("coverage_matrix_id", "")),
        )
        epoch = self._coverage_epochs.verify_current(
            task_id=state.session.task_id,
            coverage_epoch_id=str(epoch_state.get("coverage_epoch_id", "")),
        )
        delivery = self._m5_f3_delivery_sources(state)
        if (
            matrix.matrix.get("coverage_epoch_id") != epoch.coverage_epoch_id
            or matrix.matrix.get("delivery_scope_contract_id")
            != delivery["delivery_scope_contract_id"]
            or matrix.matrix.get("status")
            not in {
                "READY_FOR_COMPLETE_REPORT_WRITING",
                "READY_FOR_PARTIAL_REPORT_WRITING",
            }
        ):
            raise ResearchTaskCoordinatorActionError(
                "Current E2o sources do not authorize report writing"
            )
        return (
            {
                **delivery,
                "coverage_epoch_id": epoch.coverage_epoch_id,
                "coverage_epoch_artifact": epoch.epoch_artifact,
                "coverage_matrix_id": matrix.coverage_matrix_id,
                "coverage_matrix_artifact": matrix.matrix_artifact,
            },
            dict(delegated),
        )

    def _advance_m5_f5(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        action: ControlAction,
        researcher_decision: Mapping[str, Any] | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        pending = state.pending_action_intent
        decision = dict(researcher_decision or {})
        decision_time: str | None = None
        terminal_workflow_id: str | None = None

        if action in {
            ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
            ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
        }:
            sources, delegated = self._m5_f5_preparation_sources(state, action=action)
            if pending is None and action is ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION:
                projected = project_task_completion_frontier(delegated)
                if projected.action is not action:
                    raise ResearchTaskCoordinatorActionError(
                        "Terminal preparation no longer matches the verified E2q frontier"
                    )
            context = {
                "action_type": action.value,
                **sources,
                "confirmed_approved_report_bound": action
                is ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
                "confirm_no_approved_e2p_report": action
                is ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
            }
        elif action is ControlAction.DECIDE_RESEARCH_TASK_TERMINAL:
            preparation = self._m5_terminal_preparation_binding(state)
            preparation_intent = self._source_intent(state, preparation)
            if preparation.child_result_id is None or preparation.child_artifact is None:
                raise ResearchTaskCoordinatorActionError(
                    "Terminal decision lacks one exact prepared E2q workflow"
                )
            if state.session.coordinator_contract_version == M5_EVIDENCE_COMPLETION_CONTRACT_VERSION:
                packet = self._control.verify_child_artifact(
                    task_id=state.session.task_id, artifact=preparation.child_artifact,
                )
                if (all(row["event_count"] == 0 for row in packet["plan_event_bindings"])
                        and decision.get("action") not in {"CANCEL_TASK", "CONTINUE_OR_REPLAN"}):
                    raise ResearchTaskCoordinatorActionError(
                        "Pre-execution Evidence cannot assert completed or exhausted execution"
                    )
            terminal_workflow_id = str(preparation.child_result_id)
            decision_time = (
                pending.decision_recorded_at_utc
                if pending is not None
                else _runtime_timestamp(self._now)
            )
            sources = {
                "task_completion_route": str(preparation_intent.task_completion_route),
                "delivery_scope_contract_id": str(preparation_intent.delivery_scope_contract_id),
                "coverage_epoch_id": str(preparation_intent.coverage_epoch_id),
                "coverage_matrix_id": str(preparation_intent.coverage_matrix_id),
                "report_writing_packet_id": preparation_intent.report_writing_packet_id,
                "report_workflow_id": preparation_intent.report_workflow_id,
                "approved_report_result_id": preparation_intent.approved_report_result_id,
                "task_completion_replan_decision_id": (
                    preparation_intent.task_completion_replan_decision_id
                ),
            }
            context = {
                "action_type": action.value,
                "terminal_workflow_id": terminal_workflow_id,
                "completion_packet_artifact": preparation.child_artifact,
                "researcher_decision": decision,
                **sources,
            }
        else:
            raise ResearchTaskCoordinatorActionError("M5 F5 action is unsupported")

        payload_sha256 = _payload_sha256(context)
        identity_kwargs = {
            "task_completion_route": str(sources["task_completion_route"]),
            "delivery_scope_contract_id": str(sources["delivery_scope_contract_id"]),
            "coverage_epoch_id": str(sources["coverage_epoch_id"]),
            "coverage_matrix_id": str(sources["coverage_matrix_id"]),
            "report_writing_packet_id": sources.get("report_writing_packet_id"),
            "report_workflow_id": sources.get("report_workflow_id"),
            "approved_report_result_id": sources.get("approved_report_result_id"),
            "terminal_workflow_id": terminal_workflow_id,
            "task_completion_replan_decision_id": sources.get("task_completion_replan_decision_id"),
        }
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=action,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=decision_time,
            execution_mode="TASK_COMPLETION_RUNTIME",
            **identity_kwargs,
        )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match the normalized M5 F5 request"
            )
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=payload_sha256,
            decision_recorded_at_utc=decision_time,
            expected_action=action,
            execution_mode="TASK_COMPLETION_RUNTIME",
            **identity_kwargs,
        )
        fixed_time = datetime.fromisoformat(intent.occurred_at_utc)
        workflow = ResearchTaskTerminalDecisionWorkflow(
            self._runs_root,
            now=lambda: fixed_time,
        )
        try:
            if action in {
                ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
                ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
            }:
                result = workflow.prepare(
                    task_id=state.session.task_id,
                    coverage_matrix_id=str(sources["coverage_matrix_id"]),
                    report_workflow_id=sources.get("report_workflow_id"),
                    report_result_id=sources.get("approved_report_result_id"),
                )
                terminal_workflow_id = str(result["workflow_id"])
                child_result_type = "research_task_completion_packet"
                child_result_id = terminal_workflow_id
                child_artifact = workflow.store.reference(
                    workflow.store.stage_path(
                        task_id=state.session.task_id,
                        workflow_id=terminal_workflow_id,
                        artifact_type="research_task_completion_packet",
                    ),
                    artifact_type="research_task_completion_packet",
                )
            else:
                result = workflow.decide(
                    task_id=state.session.task_id,
                    workflow_id=str(terminal_workflow_id),
                    researcher_decision=decision,
                )
                if result["terminal_created"]:
                    child_result_type = "research_task_terminal_manifest"
                    child_result_id = str(result["terminal_decision_id"])
                    child_artifact = dict(
                        result["current_research_task_terminal_pointer"][
                            "terminal_manifest_artifact"
                        ]
                    )
                else:
                    child_result_type = "research_task_terminal_nonterminal_decision"
                    child_result_id = str(terminal_workflow_id)
                    child_artifact = workflow.store.reference(
                        workflow.store.stage_path(
                            task_id=state.session.task_id,
                            workflow_id=str(terminal_workflow_id),
                            artifact_type="research_task_terminal_decision",
                        ),
                        artifact_type="research_task_terminal_decision",
                    )
        except ResearchTaskTerminalDecisionError as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=child_artifact,
        )
        return self._project_state(transaction.state())

    def _m5_f5_preparation_sources(
        self,
        state: ControlState,
        *,
        action: ControlAction,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        delegated = dict(self._completion.discover(task_id=state.session.task_id))
        matrix_state = delegated.get("coverage_matrix")
        epoch_state = delegated.get("coverage_epoch")
        if not isinstance(matrix_state, Mapping) or not isinstance(epoch_state, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "M5 F5 requires one exact current E2o matrix and epoch"
            )
        matrix = self._coverage_matrices.verify_current(
            task_id=state.session.task_id,
            coverage_matrix_id=str(matrix_state.get("coverage_matrix_id", "")),
        )
        epoch = self._coverage_epochs.verify_current(
            task_id=state.session.task_id,
            coverage_epoch_id=str(epoch_state.get("coverage_epoch_id", "")),
        )
        delivery = self._m5_f3_delivery_sources(state)
        if (
            matrix.matrix.get("coverage_epoch_id") != epoch.coverage_epoch_id
            or matrix.matrix.get("delivery_scope_contract_id")
            != delivery["delivery_scope_contract_id"]
        ):
            raise ResearchTaskCoordinatorActionError(
                "Current E2o identities do not authorize terminal preparation"
            )
        sources: dict[str, Any] = {
            **delivery,
            "coverage_epoch_id": epoch.coverage_epoch_id,
            "coverage_epoch_artifact": epoch.epoch_artifact,
            "coverage_matrix_id": matrix.coverage_matrix_id,
            "coverage_matrix_artifact": matrix.matrix_artifact,
            "report_writing_packet_id": None,
            "report_workflow_id": None,
            "approved_report_result_id": None,
            "task_completion_replan_decision_id": None,
        }
        if action is ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION:
            report = self._m5_f5_approved_report(state, delegated=delegated)
            if matrix.matrix.get("status") not in {
                "READY_FOR_COMPLETE_REPORT_WRITING",
                "READY_FOR_PARTIAL_REPORT_WRITING",
            }:
                raise ResearchTaskCoordinatorActionError(
                    "Ordinary E2q preparation requires a report-ready coverage matrix"
                )
            sources.update(
                {
                    "task_completion_route": "NORMAL",
                    "report_writing_packet_id": report["source_report_writing_packet_id"],
                    "report_workflow_id": report["workflow_id"],
                    "approved_report_result_id": report["result_id"],
                }
            )
        else:
            status = str(matrix.matrix.get("status"))
            if status == "REPLAN_REQUIRED":
                resolutions = self._m5_resolution_decisions(state)
                if not resolutions or resolutions[-1][1].get("action") != "CANCEL_TASK":
                    raise ResearchTaskCoordinatorActionError(
                        "REPLAN_REQUIRED no-report E2q requires the exact cancellation decision"
                    )
                sources["task_completion_replan_decision_id"] = resolutions[-1][1]["decision_id"]
            elif status != "BLOCKED":
                raise ResearchTaskCoordinatorActionError(
                    "No-report E2q preparation requires BLOCKED or cancelled REPLAN_REQUIRED"
                )
            sources["task_completion_route"] = "BLOCKED_NO_REPORT"
        return sources, delegated

    def _m5_f5_approved_report(
        self,
        state: ControlState,
        *,
        delegated: Mapping[str, Any],
    ) -> dict[str, Any]:
        selection_binding = self._m5_active_report_bindings(state).get(
            ControlAction.SELECT_APPROVED_REPORT
        )
        if selection_binding is not None:
            selection = self._m5_decisions.load_approved_report_selection(
                task_id=state.session.task_id,
                selection_id=str(selection_binding.child_result_id),
            )
            workflow_id = str(selection.selection["selected_report_workflow_id"])
            result_id = str(selection.selection["selected_report_result_id"])
        else:
            report = delegated.get("report")
            if not isinstance(report, Mapping):
                raise ResearchTaskCoordinatorActionError(
                    "Ordinary E2q preparation lacks one exact approved report"
                )
            workflow_id = str(report.get("workflow_id", ""))
            result_id = str(report.get("result_id", ""))
        manifest = self._report_workflow_store.verify_current_manifest(
            task_id=state.session.task_id,
            workflow_id=workflow_id,
            result_id=result_id,
        )
        if manifest.get("status") != "FULL_RESEARCH_TASK_REPORT_APPROVED":
            raise ResearchTaskCoordinatorActionError("Selected E2p report is not approved for E2q")
        return manifest

    def _m5_terminal_preparation_binding(self, state: ControlState) -> ControlEvent:
        bindings = self._m5_active_bindings(state)
        candidates = [
            binding
            for action in {
                ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
                ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
            }
            if (binding := bindings.get(action)) is not None
        ]
        if len(candidates) != 1:
            raise ResearchTaskCoordinatorActionError(
                "Terminal decision requires one unambiguous prepared E2q workflow"
            )
        return candidates[0]

    def _report_manifest_artifact(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        workflow_id = str(manifest["workflow_id"])
        result_id = str(manifest["result_id"])
        return self._report_workflow_store.reference(
            self._report_workflow_store.workflow_directory(str(manifest["task_id"]), workflow_id)
            / "final"
            / result_id
            / "research_task_report_manifest.json",
            artifact_type="research_task_report_manifest",
        )

    def _m5_f3_delivery_sources(self, state: ControlState) -> dict[str, Any]:
        bindings = self._m5_active_bindings(state)
        contract_binding = (
            bindings.get(ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL)
            or bindings.get(ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL)
        )
        approval_binding = bindings.get(ControlAction.DECIDE_DELIVERY_SCOPE_RESULT)
        if (
            contract_binding is None
            or contract_binding.child_result_id is None
            or approval_binding is None
            or approval_binding.child_result_id is None
            or approval_binding.child_artifact is None
        ):
            raise ResearchTaskCoordinatorActionError(
                "M5 F3 requires one approved active delivery-scope contract"
            )
        contract = self._delivery_scope_contracts.load(
            task_id=state.session.task_id,
            delivery_scope_contract_id=str(contract_binding.child_result_id),
        )
        approval = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=approval_binding.child_artifact,
        )
        if (
            approval.get("status") != "DELIVERY_SCOPE_APPROVED"
            or approval.get("delivery_scope_contract_id") != contract.delivery_scope_contract_id
            or approval.get("approval_id") != approval_binding.child_result_id
        ):
            raise ResearchTaskCoordinatorActionError(
                "Active delivery scope lacks a positive bound approval"
            )
        return {
            "delivery_scope_contract_id": contract.delivery_scope_contract_id,
            "delivery_scope_contract_artifact": contract.contract_artifact,
            "delivery_scope_approval_id": str(approval_binding.child_result_id),
            "delivery_scope_approval_artifact": dict(approval_binding.child_artifact),
        }

    def _require_existing_execution_frontier(self, state: ControlState) -> None:
        try:
            execution = self._execution_releases.resolve(
                state=state,
                allow_existing_coverage_epoch=True,
            )
        except CoordinatorExecutionError as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error
        if not any(
            node.status
            in {
                WorkNodeRuntimeStatus.READY,
                WorkNodeRuntimeStatus.RUNNING,
                WorkNodeRuntimeStatus.REVIEW_REQUIRED,
                WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            }
            for node in execution.current_history.state.nodes
        ):
            raise ResearchTaskCoordinatorActionError(
                "CONTINUE_EXISTING_EXECUTION requires one current executable Plan frontier"
            )

    def _advance_m4b(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        action: ControlAction,
        operator_reason: str | None,
        retry_decision: Mapping[str, Any] | None,
        review_payload: Mapping[str, Any] | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        """Perform one release-bound M4b action and bind one durable outcome."""

        if action is ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS:
            if any(
                value is not None for value in (operator_reason, retry_decision, review_payload)
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Typed input binding accepts no execution or review payload"
                )
            return self._advance_m4c_binding(
                transaction=transaction,
                state=state,
                snapshot=snapshot,
                expected_action_key_sha256=expected_action_key_sha256,
            )

        if action is ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT:
            if retry_decision is not None or review_payload is not None:
                raise ResearchTaskCoordinatorActionError(
                    "Interrupted recovery accepts only an operator reason"
                )
            return self._advance_interrupted_attempt_recovery(
                transaction=transaction,
                state=state,
                snapshot=snapshot,
                operator_reason=operator_reason,
                expected_action_key_sha256=expected_action_key_sha256,
            )
        if action is ControlAction.DECIDE_WORK_NODE_RETRY:
            if operator_reason is not None or review_payload is not None:
                raise ResearchTaskCoordinatorActionError(
                    "Retry adjudication accepts only its researcher decision"
                )
            return self._advance_retry_decision(
                transaction=transaction,
                state=state,
                snapshot=snapshot,
                retry_decision=retry_decision,
                expected_action_key_sha256=expected_action_key_sha256,
            )
        if action is ControlAction.FINALIZE_WORK_NODE_REVIEW:
            if operator_reason is not None or retry_decision is not None:
                raise ResearchTaskCoordinatorActionError(
                    "Scientific review accepts only its structured review payload"
                )
            return self._advance_work_node_review(
                transaction=transaction,
                state=state,
                snapshot=snapshot,
                review_payload=review_payload,
                expected_action_key_sha256=expected_action_key_sha256,
            )
        if action is not ControlAction.EXECUTE_NEXT_WORK_NODE:
            raise ResearchTaskCoordinatorActionError(
                "This M4b action contract is not implemented yet"
            )
        if retry_decision is not None or review_payload is not None:
            raise ResearchTaskCoordinatorActionError(
                "WorkNode execution accepts no retry or review payload"
            )

        pending = state.pending_action_intent
        if pending is not None:
            return self._recover_pending_execution_outcome(
                transaction=transaction,
                state=state,
                intent=pending,
                operator_reason=operator_reason,
                expected_action_key_sha256=expected_action_key_sha256,
            )
        if operator_reason is not None:
            raise ResearchTaskCoordinatorActionError(
                "A fresh WorkNode execution does not accept an operator reason"
            )

        context = snapshot.get("next_action_context")
        if not isinstance(context, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "M4b execution snapshot omitted its exact release context"
            )
        release_id = str(context.get("execution_release_id", ""))
        release_artifact_value = context.get("execution_release_artifact")
        if not isinstance(release_artifact_value, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "M4b execution snapshot omitted its release Artifact"
            )
        release_artifact = dict(release_artifact_value)
        release, authoritative_artifact = self._execution_release_store.load(
            task_id=state.session.task_id,
            execution_release_id=release_id,
        )
        if (
            release_artifact != authoritative_artifact
            or release.get("plan_id") != context.get("plan_id")
            or release.get("work_node_id") != context.get("work_node_id")
            or release.get("attempt_number_to_claim") != context.get("attempt_number")
        ):
            raise ResearchTaskCoordinatorActionError(
                "M4b execution snapshot differs from its authoritative release"
            )
        intent_payload = {
            "execution_release_id": release_id,
            "execution_release_artifact": release_artifact,
            "plan_id": release["plan_id"],
            "work_node_id": release["work_node_id"],
            "attempt_number": release["attempt_number_to_claim"],
        }
        payload_sha256 = _payload_sha256(intent_payload)
        identity_options = {
            "plan_id": str(release["plan_id"]),
            "work_node_id": str(release["work_node_id"]),
            "attempt_number": int(release["attempt_number_to_claim"]),
            "execution_release_sha256": str(release_artifact["sha256"]),
            "prior_outcome_id": (
                str(release["retry_authorization"]["prior_outcome_id"])
                if isinstance(release.get("retry_authorization"), Mapping)
                else None
            ),
        }
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=action,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=None,
            **identity_options,
        )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match the normalized request"
            )
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=payload_sha256,
            expected_action=action,
            **identity_options,
        )

        execution_error: Exception | None = None
        try:
            release_pair = (release.get("schema_version"), release.get("status"))
            if release_pair == ("1.0.0", "READY_FOR_ROOT_EXECUTION"):
                self._plan_executor.execute_released(
                    runs_root=self._runs_root,
                    control_state=transaction.state(),
                    execution_release_id=release_id,
                    execution_release_artifact=release_artifact,
                )
            elif release_pair == ("3.0.0", "READY_FOR_DEPENDENT_EXECUTION"):
                self._plan_executor.execute_dependent_released(
                    runs_root=self._runs_root,
                    control_state=transaction.state(),
                    execution_release_id=release_id,
                    execution_release_artifact=release_artifact,
                )
            else:
                raise ResearchTaskCoordinatorActionError(
                    "Execution release does not match a supported literal dispatch pair"
                )
        except (
            AnalysisPlanExecutionError,
            PlanExecutionError,
            CoordinatorExecutionError,
        ) as error:
            execution_error = error
        except Exception as error:  # noqa: BLE001 - persisted fail-closed boundary
            execution_error = error

        source_event = self._m4b_attempt_event(
            task_id=state.session.task_id,
            plan_id=str(release["plan_id"]),
            work_node_id=str(release["work_node_id"]),
            attempt_number=int(release["attempt_number_to_claim"]),
        )
        if (
            source_event is not None
            and source_event.event_type is WorkNodeEventType.EXECUTION_SUCCEEDED
        ):
            outcome_class = "EXECUTION_REVIEW_REQUIRED"
            error_code = None
        elif (
            source_event is not None
            and source_event.event_type is WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED
        ):
            outcome_class = "EXECUTION_TERMINAL_COMPLETED"
            error_code = None
        elif (
            source_event is not None
            and source_event.event_type is WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED
        ):
            outcome_class = "EXECUTION_TERMINAL_BLOCKED"
            error_code = None
        elif (
            source_event is not None
            and source_event.event_type is WorkNodeEventType.EXECUTION_FAILED
        ):
            runtime = self._plan_execution_store.state(
                task_id=state.session.task_id,
                plan_id=str(release["plan_id"]),
            ).node(str(release["work_node_id"]))
            outcome_class = (
                "EXECUTION_FAILED_RETRYABLE"
                if runtime.status is WorkNodeRuntimeStatus.FAILED_RETRYABLE
                else "EXECUTION_BLOCKED"
            )
            error_code = "WORK_NODE_EXECUTION_FAILED"
        else:
            outcome_class = "EXECUTION_BLOCKED"
            error_code = (
                "WORK_NODE_EXECUTION_INCOMPLETE"
                if source_event is not None
                else "WORK_NODE_EXECUTION_NOT_STARTED"
            )
        if execution_error is None and outcome_class == "EXECUTION_BLOCKED":
            error_code = "WORK_NODE_TERMINAL_EVENT_MISSING"

        outcome = build_action_outcome(
            intent=intent,
            control_session_id=state.session.control_session_id,
            outcome_class=outcome_class,
            execution_release_id=release_id,
            execution_release_artifact=release_artifact,
            source_work_node_event=source_event,
            error_code=error_code,
        )
        outcome_artifact = self._action_outcomes.persist(outcome)
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id=str(outcome["action_outcome_id"]),
            child_artifact=outcome_artifact,
        )
        return self._project_state(transaction.state())

    def _advance_m4c_binding(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        """Persist exactly one typed input binding and never invoke its consumer."""

        pending = state.pending_action_intent
        if pending is not None:
            if pending.action_type is not ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS:
                raise ResearchTaskCoordinatorActionError(
                    "Pending post-bootstrap intent is not typed input binding"
                )
            plan_id = str(pending.plan_id)
            work_node_id = str(pending.work_node_id)
        else:
            context = snapshot.get("next_action_context")
            if not isinstance(context, Mapping):
                raise ResearchTaskCoordinatorActionError(
                    "Typed input binding omitted its WorkNode context"
                )
            plan_id = str(context.get("plan_id", ""))
            work_node_id = str(context.get("work_node_id", ""))
        retry_authorization: dict[str, Any] | None = None
        try:
            candidate = self._execution_releases.build_input_binding_candidate(
                state=state,
                work_node_id=work_node_id,
                retry_authorization=retry_authorization,
            )
        except CoordinatorExecutionError as error:
            if error.code != "WORK_NODE_NOT_READY":
                if pending is not None:
                    return self._m4c_recovery_required(
                        transaction.state(),
                        code="INPUT_BINDING_RECOVERY_SOURCE_CHANGED",
                        effect=(
                            "The original binding intent remains unmatched; no replacement "
                            "bundle or consumer execution is allowed."
                        ),
                        detail=str(error),
                    )
                raise ResearchTaskCoordinatorActionError(str(error)) from error
            retry_authorization = self._dependent_retry_authorization(
                state=state,
                plan_id=plan_id,
                work_node_id=work_node_id,
            )
            try:
                candidate = self._execution_releases.build_input_binding_candidate(
                    state=state,
                    work_node_id=work_node_id,
                    retry_authorization=retry_authorization,
                )
            except CoordinatorExecutionError as retry_error:
                if pending is not None:
                    return self._m4c_recovery_required(
                        transaction.state(),
                        code="INPUT_BINDING_RECOVERY_SOURCE_CHANGED",
                        effect=(
                            "The original binding intent remains unmatched; no replacement "
                            "bundle or consumer execution is allowed."
                        ),
                        detail=str(retry_error),
                    )
                raise ResearchTaskCoordinatorActionError(str(retry_error)) from retry_error
        if candidate["plan_id"] != plan_id or candidate["consumer_work_node_id"] != work_node_id:
            raise ResearchTaskCoordinatorActionError(
                "Typed input candidate differs from the selected Plan frontier"
            )
        action_payload: Mapping[str, Any] = candidate
        if retry_authorization is not None:
            action_payload = {
                "binding_candidate": candidate,
                "retry_authorization": retry_authorization,
            }
        payload_sha256 = _payload_sha256(action_payload)
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=None,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=None,
            execution_release_sha256=None,
            prior_outcome_id=None,
        )
        if pending is not None and (
            pending.payload_sha256 != payload_sha256
            or pending.action_key_sha256 != action_key
            or pending.plan_id != plan_id
            or pending.work_node_id != work_node_id
        ):
            return self._m4c_recovery_required(
                transaction.state(),
                code="INPUT_BINDING_RECOVERY_SOURCE_CHANGED",
                effect=(
                    "The original binding intent remains unmatched; the changed source "
                    "requires explicit engineering resolution."
                ),
                detail=None,
            )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match typed input binding"
            )
        intent = transaction.append_action_intent(
            action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            payload_sha256=payload_sha256,
            expected_action=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=None,
            execution_release_sha256=None,
            prior_outcome_id=None,
        )
        try:
            artifact = self._input_binding_store.persist(candidate)
        except WorkNodeInputBindingError as error:
            return self._m4c_recovery_required(
                transaction.state(),
                code=error.code,
                effect=("The binding intent remains unmatched; no dependent action is allowed."),
                detail=str(error),
            )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="work_node_input_binding",
            child_result_id=str(candidate["work_node_input_binding_id"]),
            child_artifact=artifact,
        )
        return self._project_state(transaction.state())

    def _dependent_retry_authorization(
        self,
        *,
        state: ControlState,
        plan_id: str,
        work_node_id: str,
    ) -> dict[str, Any] | None:
        """Reconstruct the one bound retry authority for a dependent rebind."""

        execution = self._execution_releases.resolve(state=state)
        if execution.current_plan.plan_id != plan_id:
            raise ResearchTaskCoordinatorActionError(
                "Dependent retry Plan differs from the current lineage head"
            )
        runtime = execution.current_history.state.node(work_node_id)
        if runtime.status is WorkNodeRuntimeStatus.READY:
            return None
        if runtime.status is not WorkNodeRuntimeStatus.FAILED_RETRYABLE:
            raise ResearchTaskCoordinatorActionError(
                "Dependent binding is not at a bindable Runtime frontier"
            )
        prior = self._latest_m4b_outcome_for_attempt(
            state,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=runtime.attempt_count,
        )
        if prior is None or prior[0].get("outcome_class") != "RETRY_AUTHORIZED":
            raise ResearchTaskCoordinatorActionError(
                "Dependent retry binding has no exact researcher authorization"
            )
        outcome, outcome_artifact, _ = prior
        retry_artifact = outcome.get("retry_decision_artifact")
        retry_id = outcome.get("retry_decision_id")
        source_event_id = outcome.get("source_work_node_event_id")
        source_event_sha = outcome.get("source_work_node_event_sha256")
        if not all(
            (
                isinstance(retry_artifact, Mapping),
                isinstance(retry_id, str),
                isinstance(source_event_id, str),
                isinstance(source_event_sha, str),
            )
        ):
            raise ResearchTaskCoordinatorActionError("Dependent retry authorization is incomplete")
        return {
            "prior_outcome_id": outcome["action_outcome_id"],
            "prior_outcome_artifact": outcome_artifact,
            "retry_decision_id": retry_id,
            "retry_decision_artifact": dict(retry_artifact),
            "failed_work_node_event_id": source_event_id,
            "failed_work_node_event_sha256": source_event_sha,
        }

    def _advance_work_node_review(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        review_payload: Mapping[str, Any] | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        if review_payload is None:
            raise ResearchTaskCoordinatorActionError(
                "WorkNode scientific review requires a structured payload"
            )
        pending = state.pending_action_intent
        if pending is not None:
            context = self._review_node_context(
                state,
                plan_id=str(pending.plan_id),
                work_node_id=str(pending.work_node_id),
                attempt_number=int(pending.attempt_number or 0),
            )
        else:
            context_value = snapshot.get("next_action_context")
            if not isinstance(context_value, Mapping):
                raise ResearchTaskCoordinatorActionError(
                    "WorkNode review snapshot omitted its exact stage context"
                )
            context = dict(context_value)
        normalized = normalize_analysis_review_payload(
            review_payload,
            task_id=state.session.task_id,
            analysis_id=str(context["analysis_id"]),
            stage_sha256=str(context["stage_artifact"]["sha256"]),
        )
        review_sha256 = _payload_sha256(normalized)
        intent_payload = {
            "analysis_id": context["analysis_id"],
            "stage_artifact": context["stage_artifact"],
            "review_payload": normalized,
            "review_payload_sha256": review_sha256,
        }
        payload_sha256 = _payload_sha256(intent_payload)
        release_artifact = context["execution_release_artifact"]
        identity_options = {
            "plan_id": str(context["plan_id"]),
            "work_node_id": str(context["work_node_id"]),
            "attempt_number": int(context["attempt_number"]),
            "execution_release_sha256": str(release_artifact["sha256"]),
            "prior_outcome_id": str(context["prior_outcome_id"]),
        }
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=ControlAction.FINALIZE_WORK_NODE_REVIEW,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=None,
            **identity_options,
        )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match WorkNode review"
            )
        intent = transaction.append_action_intent(
            action_type=ControlAction.FINALIZE_WORK_NODE_REVIEW,
            payload_sha256=payload_sha256,
            expected_action=ControlAction.FINALIZE_WORK_NODE_REVIEW,
            **identity_options,
        )
        try:
            self._analysis_reviews.finalize(
                runs_root=self._runs_root,
                task_id=state.session.task_id,
                analysis_id=str(context["analysis_id"]),
                review_payload=normalized,
            )
        except AnalysisWorkflowError as error:
            message = str(error)
            if not message.startswith(
                ("PARTIAL_ANALYSIS_REVIEW_BUNDLE", "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE")
            ):
                raise
            source_event = self._m4b_attempt_event(
                task_id=state.session.task_id,
                plan_id=str(context["plan_id"]),
                work_node_id=str(context["work_node_id"]),
                attempt_number=int(context["attempt_number"]),
            )
            if source_event is None:
                raise ResearchTaskCoordinatorActionError(
                    "Unattributable review has no authoritative WorkNode source"
                ) from error
            error_code = (
                "PARTIAL_ANALYSIS_REVIEW_BUNDLE"
                if message.startswith("PARTIAL_ANALYSIS_REVIEW_BUNDLE")
                else "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE"
            )
            outcome = build_action_outcome(
                intent=intent,
                control_session_id=state.session.control_session_id,
                outcome_class="REVIEW_BLOCKED",
                execution_release_id=str(context["execution_release_id"]),
                execution_release_artifact=release_artifact,
                source_work_node_event=source_event,
                source_artifacts=(dict(context["stage_artifact"]),),
                error_code=error_code,
            )
            artifact = self._action_outcomes.persist(outcome)
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type="research_task_action_outcome",
                child_result_id=str(outcome["action_outcome_id"]),
                child_artifact=artifact,
            )
            return self._project_state(transaction.state())

        runtime = self._plan_executor.reconcile_analysis_review(
            runs_root=self._runs_root,
            task_id=state.session.task_id,
            analysis_id=str(context["analysis_id"]),
        )
        source_event = self._m4b_attempt_event(
            task_id=state.session.task_id,
            plan_id=str(context["plan_id"]),
            work_node_id=str(context["work_node_id"]),
            attempt_number=int(context["attempt_number"]),
        )
        if source_event is None:
            raise ResearchTaskCoordinatorActionError(
                "WorkNode review reconciliation produced no authoritative event"
            )
        outcome_class = {
            WorkNodeRuntimeStatus.COMPLETED: "REVIEW_COMPLETED",
            WorkNodeRuntimeStatus.REVISION_REQUIRED: "REVIEW_REVISION_REQUIRED",
            WorkNodeRuntimeStatus.BLOCKED: "REVIEW_BLOCKED",
        }.get(runtime.status)
        if outcome_class is None:
            raise ResearchTaskCoordinatorActionError(
                "WorkNode review reconciliation returned an invalid state"
            )
        outcome = build_action_outcome(
            intent=intent,
            control_session_id=state.session.control_session_id,
            outcome_class=outcome_class,
            execution_release_id=str(context["execution_release_id"]),
            execution_release_artifact=release_artifact,
            source_work_node_event=source_event,
            source_artifacts=(dict(context["stage_artifact"]),),
            error_code=None,
        )
        outcome_artifact = self._action_outcomes.persist(outcome)
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id=str(outcome["action_outcome_id"]),
            child_artifact=outcome_artifact,
        )
        return self._project_state(transaction.state())

    def _review_node_context(
        self,
        state: ControlState,
        *,
        plan_id: str,
        work_node_id: str,
        attempt_number: int,
    ) -> dict[str, Any]:
        event = self._m4b_attempt_event(
            task_id=state.session.task_id,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
        )
        if (
            event is None
            or event.event_type is not WorkNodeEventType.EXECUTION_SUCCEEDED
            or event.artifact is None
        ):
            raise ResearchTaskCoordinatorActionError(
                "WorkNode review requires the exact successful stage event"
            )
        stage_artifact = event.artifact.to_dict()
        stage = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=stage_artifact,
        )
        analysis_id = stage.get("analysis_id")
        if not isinstance(analysis_id, str) or not analysis_id:
            raise ResearchTaskCoordinatorActionError("WorkNode stage omitted its analysis identity")
        prior = self._latest_m4b_outcome_for_attempt(
            state,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
        )
        if prior is None or prior[0].get("outcome_class") != ("EXECUTION_REVIEW_REQUIRED"):
            raise ResearchTaskCoordinatorActionError(
                "WorkNode review has no exact execution outcome predecessor"
            )
        prior_outcome = prior[0]
        release_artifact = prior_outcome.get("execution_release_artifact")
        release_id = prior_outcome.get("execution_release_id")
        if not isinstance(release_artifact, Mapping) or not isinstance(release_id, str):
            raise ResearchTaskCoordinatorActionError(
                "WorkNode review predecessor omitted its execution release"
            )
        return {
            "plan_id": plan_id,
            "work_node_id": work_node_id,
            "attempt_number": attempt_number,
            "analysis_id": analysis_id,
            "stage_artifact": stage_artifact,
            "execution_release_id": release_id,
            "execution_release_artifact": dict(release_artifact),
            "prior_outcome_id": prior_outcome["action_outcome_id"],
        }

    def _recover_pending_execution_outcome(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        intent: ControlEvent,
        operator_reason: str | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        """Bind observed child state without re-invoking an interrupted workflow."""

        if intent.action_type is not ControlAction.EXECUTE_NEXT_WORK_NODE:
            raise ResearchTaskCoordinatorActionError(
                "Pending M4b recovery is not an execution action"
            )
        if (
            expected_action_key_sha256 is not None
            and expected_action_key_sha256 != intent.action_key_sha256
        ):
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match the pending execution intent"
            )
        releases_root = self._runs_root / state.session.task_id / "execution_releases"
        matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
        if releases_root.is_dir():
            for candidate in sorted(releases_root.iterdir()):
                try:
                    release, artifact = self._execution_release_store.load(
                        task_id=state.session.task_id,
                        execution_release_id=candidate.name,
                    )
                except CoordinatorExecutionError:
                    continue
                if (
                    artifact.get("sha256") == intent.execution_release_sha256
                    and release.get("plan_id") == intent.plan_id
                    and release.get("work_node_id") == intent.work_node_id
                    and release.get("attempt_number_to_claim") == intent.attempt_number
                ):
                    matches.append((release, artifact))
        if len(matches) != 1:
            raise ResearchTaskCoordinatorActionError(
                "Pending execution release cannot be resolved uniquely"
            )
        release, release_artifact = matches[0]
        source_event = self._m4b_attempt_event(
            task_id=state.session.task_id,
            plan_id=str(intent.plan_id),
            work_node_id=str(intent.work_node_id),
            attempt_number=int(intent.attempt_number or 0),
        )
        if (
            source_event is not None
            and source_event.event_type is WorkNodeEventType.EXECUTION_STARTED
        ):
            release_pair = (release.get("schema_version"), release.get("status"))
            if release_pair == ("3.0.0", "READY_FOR_DEPENDENT_EXECUTION"):
                try:
                    self._plan_executor.execute_dependent_released(
                        runs_root=self._runs_root,
                        control_state=state,
                        execution_release_id=str(release["execution_release_id"]),
                        execution_release_artifact=release_artifact,
                    )
                except AnalysisPlanExecutionError as error:
                    if error.code != "DEPENDENT_TERMINAL_NOT_AVAILABLE":
                        raise ResearchTaskCoordinatorActionError(str(error)) from error
                    if operator_reason is None:
                        raise ResearchTaskCoordinatorActionError(
                            "Interrupted dependent attempt requires an explicit operator reason"
                        ) from error
                    self._plan_executor.recover_interrupted_attempt(
                        runs_root=self._runs_root,
                        task_id=state.session.task_id,
                        plan_id=str(intent.plan_id),
                        work_node_id=str(intent.work_node_id),
                        reason=_normalized_operator_reason(operator_reason),
                    )
            else:
                stage = self._recoverable_attempt_stage(
                    intent=intent,
                    release=release,
                    started_event=source_event,
                )
                if stage is not None:
                    if operator_reason is not None:
                        raise ResearchTaskCoordinatorActionError(
                            "Operator reason is not accepted when an exact stage can be adopted"
                        )
                    plan = ResearchPlanStore(self._runs_root).load(
                        task_id=state.session.task_id,
                        plan_id=str(intent.plan_id),
                    )
                    self._plan_execution_store.record_execution_succeeded(
                        plan=plan,
                        work_node_id=str(intent.work_node_id),
                        attempt_id=source_event.attempt_id,
                        stage_manifest=stage,
                        expected_plan_context=dict(stage["plan_context"]),
                    )
                else:
                    reason = _normalized_operator_reason(operator_reason)
                    self._plan_executor.recover_interrupted_attempt(
                        runs_root=self._runs_root,
                        task_id=state.session.task_id,
                        plan_id=str(intent.plan_id),
                        work_node_id=str(intent.work_node_id),
                        reason=reason,
                    )
            source_event = self._m4b_attempt_event(
                task_id=state.session.task_id,
                plan_id=str(intent.plan_id),
                work_node_id=str(intent.work_node_id),
                attempt_number=int(intent.attempt_number or 0),
            )
            if source_event is None:
                raise ResearchTaskCoordinatorActionError(
                    "Interrupted execution recovery produced no authoritative event"
                )
            if source_event.event_type is WorkNodeEventType.EXECUTION_SUCCEEDED:
                outcome_class = "EXECUTION_REVIEW_REQUIRED"
                error_code = None
            elif source_event.event_type is (WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED):
                outcome_class = "EXECUTION_TERMINAL_COMPLETED"
                error_code = None
            elif source_event.event_type is (WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED):
                outcome_class = "EXECUTION_TERMINAL_BLOCKED"
                error_code = None
            elif (
                source_event.event_type is WorkNodeEventType.EXECUTION_FAILED
                and source_event.error_code == "INTERRUPTED_EXECUTION"
            ):
                outcome_class = "INTERRUPTED_ATTEMPT_ABANDONED"
                error_code = "INTERRUPTED_EXECUTION"
            else:
                raise ResearchTaskCoordinatorActionError(
                    "Interrupted execution recovery produced an unexpected event"
                )
        elif source_event is None:
            raise ResearchTaskCoordinatorActionError(
                "Pending execution has no authoritative WorkNode event to bind"
            )
        elif source_event.event_type is WorkNodeEventType.EXECUTION_SUCCEEDED:
            outcome_class = "EXECUTION_REVIEW_REQUIRED"
            error_code = None
        elif source_event.event_type is WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED:
            outcome_class = "EXECUTION_TERMINAL_COMPLETED"
            error_code = None
        elif source_event.event_type is WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED:
            outcome_class = "EXECUTION_TERMINAL_BLOCKED"
            error_code = None
        elif source_event.event_type is WorkNodeEventType.EXECUTION_FAILED:
            if source_event.error_code == "INTERRUPTED_EXECUTION":
                outcome_class = "INTERRUPTED_ATTEMPT_ABANDONED"
                error_code = "INTERRUPTED_EXECUTION"
            else:
                runtime = self._plan_execution_store.state(
                    task_id=state.session.task_id,
                    plan_id=str(intent.plan_id),
                ).node(str(intent.work_node_id))
                outcome_class = (
                    "EXECUTION_FAILED_RETRYABLE"
                    if runtime.status is WorkNodeRuntimeStatus.FAILED_RETRYABLE
                    else "EXECUTION_BLOCKED"
                )
                error_code = "WORK_NODE_EXECUTION_FAILED"
        else:
            outcome_class = "EXECUTION_BLOCKED"
            error_code = "INTERRUPTED_WORK_NODE_STILL_RUNNING"
        outcome = build_action_outcome(
            intent=intent,
            control_session_id=state.session.control_session_id,
            outcome_class=outcome_class,
            execution_release_id=str(release["execution_release_id"]),
            execution_release_artifact=release_artifact,
            source_work_node_event=source_event,
            error_code=error_code,
        )
        outcome_artifact = self._action_outcomes.persist(outcome)
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id=str(outcome["action_outcome_id"]),
            child_artifact=outcome_artifact,
        )
        return self._project_state(transaction.state())

    def _recoverable_attempt_stage(
        self,
        *,
        intent: ControlEvent,
        release: Mapping[str, Any],
        started_event: WorkNodeEvent,
    ) -> dict[str, Any] | None:
        plan = ResearchPlanStore(self._runs_root).load(
            task_id=intent.task_id,
            plan_id=str(intent.plan_id),
        )
        nodes = [node for node in plan.nodes if node.work_node_id == intent.work_node_id]
        if len(nodes) != 1:
            raise ResearchTaskCoordinatorActionError(
                "Interrupted attempt WorkNode is absent or duplicated"
            )
        node = nodes[0]
        expected = {
            "plan_context_version": "2.0.0",
            "plan_id": plan.plan_id,
            "plan_version": str(plan.plan_version),
            "work_node_id": node.work_node_id,
            "question_node_id": node.question_node_id,
            "capability_id": node.capability_id,
            "capability_version": node.capability_version,
            "attempt_id": started_event.attempt_id,
            "attempt_number": started_event.attempt_number,
            "execution_release_id": release["execution_release_id"],
            "execution_release_sha256": intent.execution_release_sha256,
            "delivery_scope_contract_id": release["scope_binding"]["delivery_scope_contract_id"],
            "input_disposition_id": release["input_disposition"]["input_disposition_id"],
        }
        analyses = self._runs_root / intent.task_id / "analyses"
        exact: list[dict[str, Any]] = []
        mismatched_attempt = False
        if analyses.is_dir():
            for bundle in sorted(analyses.iterdir()):
                if bundle.name.startswith(".") or not bundle.is_dir():
                    continue
                path = bundle / "stage_manifest.json"
                if not path.is_file():
                    continue
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(payload, dict) or payload.get("status") != (
                    "SCIENTIFIC_REVIEW_REQUIRED"
                ):
                    continue
                context = payload.get("plan_context")
                if not isinstance(context, Mapping):
                    continue
                if context.get("attempt_id") == started_event.attempt_id:
                    if dict(context) == expected:
                        exact.append(payload)
                    else:
                        mismatched_attempt = True
        if mismatched_attempt:
            raise ResearchTaskCoordinatorActionError(
                "An attempt-bound stage exists with mismatched v2 identity"
            )
        if len(exact) > 1:
            raise ResearchTaskCoordinatorActionError(
                "More than one exact stage matches the interrupted attempt"
            )
        return exact[0] if exact else None

    def _advance_interrupted_attempt_recovery(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        operator_reason: str | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        reason = _normalized_operator_reason(operator_reason)
        pending = state.pending_action_intent
        if pending is not None:
            if pending.action_type is not ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT:
                raise ResearchTaskCoordinatorActionError(
                    "Pending M4b intent is not interrupted-attempt recovery"
                )
            plan_id = str(pending.plan_id)
            work_node_id = str(pending.work_node_id)
            attempt_number = int(pending.attempt_number or 0)
            intent = pending
            if (
                expected_action_key_sha256 is not None
                and expected_action_key_sha256 != intent.action_key_sha256
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Expected action key does not match pending interrupted recovery"
                )
        else:
            context = snapshot.get("next_action_context")
            if not isinstance(context, Mapping):
                raise ResearchTaskCoordinatorActionError(
                    "Interrupted recovery omitted its WorkNode context"
                )
            plan_id = str(context.get("plan_id", ""))
            work_node_id = str(context.get("work_node_id", ""))
            attempt_number = int(context.get("attempt_number", 0))
            intent = None
        source_event = self._m4b_attempt_event(
            task_id=state.session.task_id,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
        )
        started_event = (
            source_event
            if source_event is not None
            and source_event.event_type is WorkNodeEventType.EXECUTION_STARTED
            else self._m4b_attempt_started_event(
                task_id=state.session.task_id,
                plan_id=plan_id,
                work_node_id=work_node_id,
                attempt_number=attempt_number,
            )
        )
        if started_event is None:
            raise ResearchTaskCoordinatorActionError(
                "Interrupted recovery has no exact source start event"
            )
        prior = self._latest_m4b_outcome_for_attempt(
            state,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
        )
        release: dict[str, Any] | None = None
        release_artifact: dict[str, Any] | None = None
        prior_outcome_id: str | None = None
        if prior is not None:
            prior_outcome, _, _ = prior
            prior_outcome_id = str(prior_outcome["action_outcome_id"])
            prior_release_id = prior_outcome.get("execution_release_id")
            prior_release_artifact = prior_outcome.get("execution_release_artifact")
            if isinstance(prior_release_id, str) and isinstance(prior_release_artifact, Mapping):
                release, release_artifact = self._execution_release_store.load(
                    task_id=state.session.task_id,
                    execution_release_id=prior_release_id,
                )
                if release_artifact != dict(prior_release_artifact):
                    raise ResearchTaskCoordinatorActionError(
                        "Interrupted recovery release differs from its prior outcome"
                    )

        if intent is None:
            if source_event is not started_event or source_event.event_id != (
                snapshot["next_action_context"].get("last_event_id")
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Interrupted recovery source is no longer the active attempt"
                )
            intent_payload = {
                "plan_id": plan_id,
                "work_node_id": work_node_id,
                "attempt_number": attempt_number,
                "source_work_node_event_id": started_event.event_id,
                "source_work_node_event_sha256": _payload_sha256(started_event.to_dict()),
            }
            payload_sha256 = _payload_sha256(intent_payload)
            identity_options = {
                "plan_id": plan_id,
                "work_node_id": work_node_id,
                "attempt_number": attempt_number,
                "execution_release_sha256": (
                    str(release_artifact["sha256"]) if release_artifact is not None else None
                ),
                "prior_outcome_id": prior_outcome_id,
            }
            action_key, _ = self._control.action_identity(
                state=state,
                action_type=ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
                payload_sha256=payload_sha256,
                provider_config_identity_sha256=None,
                decision_recorded_at_utc=None,
                **identity_options,
            )
            if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
                raise ResearchTaskCoordinatorActionError(
                    "Expected action key does not match interrupted recovery"
                )
            intent = transaction.append_action_intent(
                action_type=ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
                payload_sha256=payload_sha256,
                expected_action=(ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT),
                **identity_options,
            )
        elif (
            intent.execution_release_sha256
            != (str(release_artifact["sha256"]) if release_artifact is not None else None)
            or intent.prior_outcome_id != prior_outcome_id
        ):
            raise ResearchTaskCoordinatorActionError(
                "Pending interrupted recovery differs from its prior release or outcome"
            )

        terminal_event = source_event
        if source_event is not None and source_event.event_type is (
            WorkNodeEventType.EXECUTION_STARTED
        ):
            release_pair = (
                (release.get("schema_version"), release.get("status"))
                if release is not None
                else None
            )
            if (
                release_pair == ("3.0.0", "READY_FOR_DEPENDENT_EXECUTION")
                and release_artifact is not None
            ):
                try:
                    self._plan_executor.inspect_dependent_terminal(
                        runs_root=self._runs_root,
                        control_state=state,
                        execution_release_id=str(release["execution_release_id"]),
                        execution_release_artifact=release_artifact,
                    )
                except AnalysisPlanExecutionError as error:
                    if error.code != "DEPENDENT_TERMINAL_NOT_AVAILABLE":
                        raise ResearchTaskCoordinatorActionError(str(error)) from error
                else:
                    raise ResearchTaskCoordinatorActionError("DEPENDENT_TERMINAL_ADOPTION_REQUIRED")
                self._plan_executor.recover_interrupted_attempt(
                    runs_root=self._runs_root,
                    task_id=state.session.task_id,
                    plan_id=plan_id,
                    work_node_id=work_node_id,
                    reason=reason,
                )
                stage = None
            else:
                stage = (
                    self._recoverable_attempt_stage(
                        intent=intent,
                        release=release,
                        started_event=started_event,
                    )
                    if release is not None
                    else None
                )
            if stage is not None:
                plan = ResearchPlanStore(self._runs_root).load(
                    task_id=state.session.task_id,
                    plan_id=plan_id,
                )
                self._plan_execution_store.record_execution_succeeded(
                    plan=plan,
                    work_node_id=work_node_id,
                    attempt_id=started_event.attempt_id,
                    stage_manifest=stage,
                    expected_plan_context=dict(stage["plan_context"]),
                )
            elif release_pair != ("3.0.0", "READY_FOR_DEPENDENT_EXECUTION"):
                self._plan_executor.recover_interrupted_attempt(
                    runs_root=self._runs_root,
                    task_id=state.session.task_id,
                    plan_id=plan_id,
                    work_node_id=work_node_id,
                    reason=reason,
                )
            terminal_event = self._m4b_attempt_event(
                task_id=state.session.task_id,
                plan_id=plan_id,
                work_node_id=work_node_id,
                attempt_number=attempt_number,
            )
        elif (
            source_event is not None
            and source_event.event_type is WorkNodeEventType.EXECUTION_FAILED
            and source_event.error_code == "INTERRUPTED_EXECUTION"
        ):
            if " ".join(str(source_event.error_message or "").split()) != reason:
                raise ResearchTaskCoordinatorActionError(
                    "Repeated interrupted recovery reason differs from the child failure"
                )
        if terminal_event is None:
            raise ResearchTaskCoordinatorActionError(
                "Interrupted recovery produced no authoritative terminal event"
            )
        if terminal_event.event_type is WorkNodeEventType.EXECUTION_SUCCEEDED:
            outcome_class = "EXECUTION_REVIEW_REQUIRED"
            error_code = None
        elif (
            terminal_event.event_type is WorkNodeEventType.EXECUTION_FAILED
            and terminal_event.error_code == "INTERRUPTED_EXECUTION"
        ):
            outcome_class = "INTERRUPTED_ATTEMPT_ABANDONED"
            error_code = "INTERRUPTED_EXECUTION"
        else:
            raise ResearchTaskCoordinatorActionError(
                "Interrupted recovery did not produce an adoptable or abandoned attempt"
            )
        outcome = build_action_outcome(
            intent=intent,
            control_session_id=state.session.control_session_id,
            outcome_class=outcome_class,
            execution_release_id=(
                str(release["execution_release_id"]) if release is not None else None
            ),
            execution_release_artifact=release_artifact,
            source_work_node_event=terminal_event,
            error_code=error_code,
        )
        artifact = self._action_outcomes.persist(outcome)
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id=str(outcome["action_outcome_id"]),
            child_artifact=artifact,
        )
        return self._project_state(transaction.state())

    def _advance_retry_decision(
        self,
        *,
        transaction: ResearchTaskControlTransaction,
        state: ControlState,
        snapshot: Mapping[str, Any],
        retry_decision: Mapping[str, Any] | None,
        expected_action_key_sha256: str | None,
    ) -> dict[str, Any]:
        context = snapshot.get("next_action_context")
        if not isinstance(context, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "Retry adjudication omitted its WorkNode context"
            )
        if retry_decision is None or set(retry_decision) != {
            "decision",
            "decided_by",
            "decided_at_utc",
            "rationale",
        }:
            raise ResearchTaskCoordinatorActionError(
                "Retry adjudication requires the exact closed researcher decision"
            )
        plan_id = str(context.get("plan_id", ""))
        work_node_id = str(context.get("work_node_id", ""))
        attempt_number = int(context.get("attempt_number", 0))
        prior = self._latest_m4b_outcome_for_attempt(
            state,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
        )
        if prior is None:
            raise ResearchTaskCoordinatorActionError(
                "Retry adjudication has no exact failed action outcome"
            )
        failed_outcome, failed_outcome_artifact, _ = prior
        if failed_outcome.get("outcome_class") not in {
            "EXECUTION_FAILED_RETRYABLE",
            "INTERRUPTED_ATTEMPT_ABANDONED",
        }:
            raise ResearchTaskCoordinatorActionError("Latest WorkNode outcome is not retryable")
        failed_event = self._m4b_attempt_event(
            task_id=state.session.task_id,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
        )
        if (
            failed_event is None
            or failed_event.event_type is not WorkNodeEventType.EXECUTION_FAILED
        ):
            raise ResearchTaskCoordinatorActionError("Retry adjudication source failure is absent")
        release_id = failed_outcome.get("execution_release_id")
        release_artifact = failed_outcome.get("execution_release_artifact")
        if not isinstance(release_id, str) or not isinstance(release_artifact, Mapping):
            raise ResearchTaskCoordinatorActionError(
                "Retry adjudication requires the failed execution release"
            )
        release, authoritative_release_artifact = self._execution_release_store.load(
            task_id=state.session.task_id,
            execution_release_id=release_id,
        )
        if authoritative_release_artifact != dict(release_artifact):
            raise ResearchTaskCoordinatorActionError("Retry adjudication release is untrusted")
        decision_record = build_retry_decision(
            failed_outcome=failed_outcome,
            failed_outcome_artifact=failed_outcome_artifact,
            source_release=release,
            source_release_artifact=authoritative_release_artifact,
            failed_event=failed_event,
            decision=str(retry_decision["decision"]),
            decided_by=str(retry_decision["decided_by"]),
            decided_at_utc=str(retry_decision["decided_at_utc"]),
            rationale=str(retry_decision["rationale"]),
        )
        intent_payload = {
            "failed_action_outcome_id": failed_outcome["action_outcome_id"],
            "retry_decision": decision_record,
        }
        payload_sha256 = _payload_sha256(intent_payload)
        identity_options = {
            "plan_id": plan_id,
            "work_node_id": work_node_id,
            "attempt_number": attempt_number,
            "execution_release_sha256": str(authoritative_release_artifact["sha256"]),
            "prior_outcome_id": str(failed_outcome["action_outcome_id"]),
        }
        action_key, _ = self._control.action_identity(
            state=state,
            action_type=ControlAction.DECIDE_WORK_NODE_RETRY,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=None,
            decision_recorded_at_utc=None,
            **identity_options,
        )
        if expected_action_key_sha256 is not None and expected_action_key_sha256 != action_key:
            raise ResearchTaskCoordinatorActionError(
                "Expected action key does not match retry adjudication"
            )
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_WORK_NODE_RETRY,
            payload_sha256=payload_sha256,
            expected_action=ControlAction.DECIDE_WORK_NODE_RETRY,
            **identity_options,
        )
        decision_artifact = self._retry_decisions.persist(decision_record)
        retry_authorized = decision_record["decision"] == "RETRY_UNCHANGED_WORK_NODE"
        outcome = build_action_outcome(
            intent=intent,
            control_session_id=state.session.control_session_id,
            outcome_class=(
                "RETRY_AUTHORIZED" if retry_authorized else "RETRY_ABANDONED_FOR_REPLAN"
            ),
            execution_release_id=release_id,
            execution_release_artifact=authoritative_release_artifact,
            source_work_node_event=failed_event,
            error_code=None,
            retry_decision_id=str(decision_record["retry_decision_id"]),
            retry_decision_artifact=decision_artifact,
        )
        outcome_artifact = self._action_outcomes.persist(outcome)
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id=str(outcome["action_outcome_id"]),
            child_artifact=outcome_artifact,
        )
        return self._project_state(transaction.state())

    def _latest_m4b_outcome_for_attempt(
        self,
        state: ControlState,
        *,
        plan_id: str,
        work_node_id: str,
        attempt_number: int,
    ) -> tuple[dict[str, Any], dict[str, Any], ControlEvent] | None:
        intents = {
            event.event_id: event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_INTENT
        }
        for binding in reversed(state.events):
            if (
                binding.event_kind is not ControlEventKind.ACTION_BINDING
                or binding.child_result_type != "research_task_action_outcome"
                or binding.child_artifact is None
            ):
                continue
            intent = intents.get(str(binding.source_action_intent_event_id))
            if (
                intent is None
                or intent.plan_id != plan_id
                or intent.work_node_id != work_node_id
                or intent.attempt_number != attempt_number
            ):
                continue
            outcome, artifact = self._action_outcomes.load(
                task_id=state.session.task_id,
                action_outcome_id=str(binding.child_result_id),
            )
            if artifact != binding.child_artifact:
                raise ResearchTaskCoordinatorActionError(
                    "Latest action outcome differs from its control binding"
                )
            return outcome, artifact, intent
        return None

    def _m4b_attempt_event(
        self,
        *,
        task_id: str,
        plan_id: str,
        work_node_id: str,
        attempt_number: int,
    ) -> WorkNodeEvent | None:
        matches = [
            event
            for event in self._plan_execution_store.events(
                task_id=task_id,
                plan_id=plan_id,
            )
            if event.work_node_id == work_node_id and event.attempt_number == attempt_number
        ]
        return matches[-1] if matches else None

    def _m4b_attempt_started_event(
        self,
        *,
        task_id: str,
        plan_id: str,
        work_node_id: str,
        attempt_number: int,
    ) -> WorkNodeEvent | None:
        matches = [
            event
            for event in self._plan_execution_store.events(
                task_id=task_id,
                plan_id=plan_id,
            )
            if event.work_node_id == work_node_id
            and event.attempt_number == attempt_number
            and event.event_type is WorkNodeEventType.EXECUTION_STARTED
        ]
        if len(matches) > 1:
            raise ResearchTaskCoordinatorActionError(
                "Attempt has more than one EXECUTION_STARTED event"
            )
        return matches[0] if matches else None

    @staticmethod
    def _host_bootstrap_action(
        action_type: ControlAction | str,
    ) -> ControlAction:
        try:
            action = ControlAction(action_type)
        except ValueError as error:
            raise ResearchTaskCoordinatorActionError("Unsupported Host model action") from error
        if action not in {
            ControlAction.DECOMPOSE,
            ControlAction.FOCUS_SELECT,
        }:
            raise ResearchTaskCoordinatorActionError(
                "Host handoff supports only DECOMPOSE or FOCUS_SELECT"
            )
        return action

    @staticmethod
    def _host_executor_identity(executor_assertion: Mapping[str, Any]) -> str:
        required = {
            "model_provider_label",
            "model_name_label",
            "host_client_label",
        }
        if set(executor_assertion) != required:
            raise ResearchTaskCoordinatorActionError("Host executor assertion has invalid fields")
        try:
            return model_executor_identity(
                model_provider_label=str(executor_assertion["model_provider_label"]),
                model_name_label=str(executor_assertion["model_name_label"]),
                host_client_label=str(executor_assertion["host_client_label"]),
            )
        except ModelActionHandoffError as error:
            raise ResearchTaskCoordinatorActionError(str(error)) from error

    def _recover_host_prepare(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        executor_identity: str,
    ) -> dict[str, Any]:
        intent = state.pending_action_intent
        expected_schema_version = (
            "5.0.0" if action is ControlAction.AUTHOR_EVIDENCE_ENTRY else "4.0.0"
        )
        if (
            intent is None
            or intent.schema_version != expected_schema_version
            or intent.action_type is not action
            or intent.model_executor_identity_sha256 != executor_identity
        ):
            raise ResearchTaskCoordinatorActionError(
                "Pending Host request differs from this prepare replay"
            )
        request, request_artifact = self._load_host_request(
            state=state,
            intent=intent,
        )
        context_packet = self._verify_current_host_request_context(
            state=state,
            action=action,
            request=request,
        )
        return self._host_prepare_result(
            state=state,
            intent=intent,
            request=request,
            request_artifact=request_artifact,
            context_packet=context_packet,
        )

    def _load_host_request(
        self,
        *,
        state: ControlState,
        intent: ControlEvent,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        artifact = intent.model_action_request_artifact
        if intent.schema_version not in {"4.0.0", "5.0.0"} or artifact is None:
            raise ModelActionHandoffError("Pending control intent is not a complete Host request")
        payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=artifact,
        )
        request_id = str(payload.get("model_action_request_id", ""))
        request, authoritative_artifact = self._model_actions.load_request(
            task_id=state.session.task_id,
            model_action_request_id=request_id,
        )
        if payload != request or authoritative_artifact != artifact:
            raise ModelActionHandoffError("Host request differs from its control intent Artifact")
        verify_model_action_request_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        build_host_model_action_source_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        return request, authoritative_artifact

    def _load_relevance_host_request(
        self,
        *,
        state: ControlState,
        intent: ControlEvent,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        artifact = intent.model_action_request_artifact
        if intent.schema_version != "7.0.0" or artifact is None:
            raise ModelActionHandoffError("Pending Relevance intent is not a complete Host request")
        payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=artifact,
        )
        request_id = str(payload.get("model_action_request_id", ""))
        request, authoritative_artifact = self._model_actions.load_request(
            task_id=state.session.task_id,
            model_action_request_id=request_id,
        )
        if payload != request or authoritative_artifact != artifact:
            raise ModelActionHandoffError(
                "Relevance Host request differs from its control intent Artifact"
            )
        verify_model_action_request_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        build_host_model_action_source_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        return request, authoritative_artifact

    def _load_explicit_claim_host_request(
        self,
        *,
        state: ControlState,
        intent: ControlEvent,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        artifact = intent.model_action_request_artifact
        if intent.schema_version != "8.0.0" or artifact is None:
            raise ModelActionHandoffError(
                "Pending Explicit Claim intent is not a complete Host request"
            )
        payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=artifact,
        )
        request_id = str(payload.get("model_action_request_id", ""))
        request, authoritative_artifact = self._model_actions.load_request(
            task_id=state.session.task_id,
            model_action_request_id=request_id,
        )
        if payload != request or authoritative_artifact != artifact:
            raise ModelActionHandoffError(
                "Explicit Claim Host request differs from its control intent Artifact"
            )
        verify_model_action_request_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        build_host_model_action_source_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        return request, authoritative_artifact

    def _load_claim_direction_host_request(
        self,
        *,
        state: ControlState,
        intent: ControlEvent,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        artifact = intent.model_action_request_artifact
        if intent.schema_version != "9.0.0" or artifact is None:
            raise ModelActionHandoffError(
                "Pending Claim Direction intent is not a complete Host request"
            )
        payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=artifact,
        )
        request_id = str(payload.get("model_action_request_id", ""))
        request, authoritative_artifact = self._model_actions.load_request(
            task_id=state.session.task_id,
            model_action_request_id=request_id,
        )
        if payload != request or authoritative_artifact != artifact:
            raise ModelActionHandoffError(
                "Claim Direction Host request differs from its control intent Artifact"
            )
        verify_model_action_request_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        build_host_model_action_source_binding(
            request=request,
            request_artifact=authoritative_artifact,
            source_action_intent=intent,
        )
        return request, authoritative_artifact

    def _claim_direction_rejected_attempt_chain(
        self,
        *,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
    ) -> list[Any]:
        first = self._claim_direction_attempts.load_authorization(
            request=request,
            request_artifact=request_artifact,
            attempt_index=1,
            predecessor_rejection=None,
        )
        first_rejection = self._claim_direction_attempts.load_rejection(authorization_bundle=first)
        if first_rejection is None:
            return []
        chain = [first_rejection]
        if first_rejection.rejection["can_retry"] is True:
            second = self._claim_direction_attempts.load_authorization_if_present(
                request=request,
                request_artifact=request_artifact,
                attempt_index=2,
                predecessor_rejection=first_rejection,
            )
            if second is not None:
                second_rejection = self._claim_direction_attempts.load_rejection(
                    authorization_bundle=second
                )
                if second_rejection is not None:
                    chain.append(second_rejection)
        return chain

    def _load_bound_claim_direction_failure(
        self,
        *,
        state: ControlState,
        binding: ControlEvent,
    ) -> dict[str, Any]:
        if (
            binding.child_result_type != "claim_direction_attempt_failure_terminal"
            or binding.model_action_receipt_artifact is not None
        ):
            raise ClaimDirectionFailureTerminalError(
                "Claim Direction hard-block binding is invalid"
            )
        intent = self._source_intent(state, binding)
        request, request_artifact = self._load_claim_direction_host_request(
            state=state,
            intent=intent,
        )
        entry_binding = self._bindings_by_action(state).get(
            ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY
        )
        if entry_binding is None:
            raise ClaimDirectionFailureTerminalError("Claim Direction hard-block lacks its entry")
        entry_bundle = self._claim_direction_entries.load(
            task_id=state.session.task_id,
            entry_id=str(entry_binding.child_result_id),
        )
        rejections = self._claim_direction_rejected_attempt_chain(
            request=request,
            request_artifact=request_artifact,
        )
        stored = self._claim_direction_failure_terminals.load(
            source_action_intent=intent,
            request=request,
            request_artifact=request_artifact,
            inner_direction_workflow_ids=entry_bundle.entry["inner_direction_workflow_ids"],
            rejected_attempts=rejections,
        )
        if (
            binding.child_result_id != stored.terminal["claim_direction_failure_terminal_id"]
            or binding.child_artifact != stored.terminal_artifact
        ):
            raise ClaimDirectionFailureTerminalError(
                "Claim Direction hard-block terminal differs from binding"
            )
        return stored.terminal

    def _load_bound_explicit_claim_failure(
        self,
        *,
        state: ControlState,
        binding: ControlEvent,
    ) -> dict[str, Any]:
        if (
            binding.child_result_type != "explicit_claim_attempt_failure_terminal"
            or binding.model_action_receipt_artifact is not None
        ):
            raise ExplicitClaimFailureTerminalError("Explicit Claim hard-block binding is invalid")
        intent = self._source_intent(state, binding)
        request, request_artifact = self._load_explicit_claim_host_request(
            state=state,
            intent=intent,
        )
        stored = self._explicit_claim_failure_terminals.load(
            source_action_intent=intent,
            request=request,
            request_artifact=request_artifact,
        )
        if (
            binding.child_result_id != stored.terminal["explicit_claim_failure_terminal_id"]
            or binding.child_artifact != stored.terminal_artifact
        ):
            raise ExplicitClaimFailureTerminalError(
                "Explicit Claim hard-block terminal differs from binding"
            )
        return stored.terminal

    def _load_bound_relevance_failure(
        self,
        *,
        state: ControlState,
        binding: ControlEvent,
    ) -> RelevanceAttemptFailureTerminalBundle:
        """Deep-verify one hard-block terminal without a Host receipt."""

        if (
            binding.child_result_type != "relevance_attempt_failure_terminal"
            or binding.model_action_receipt_artifact is not None
        ):
            raise RelevanceAttemptFailureTerminalError(
                "Relevance hard-block binding identity is invalid"
            )
        intent = self._source_intent(state, binding)
        request, request_artifact = self._load_relevance_host_request(
            state=state,
            intent=intent,
        )
        stored = self._relevance_failure_terminals.load(
            source_action_intent=intent,
            request=request,
            request_artifact=request_artifact,
        )
        if (
            binding.child_result_id != stored.terminal.relevance_failure_terminal_id
            or binding.child_artifact != stored.terminal_artifact
        ):
            raise RelevanceAttemptFailureTerminalError(
                "Relevance hard-block terminal differs from its control binding"
            )
        return stored

    def _load_bound_relevance_result(
        self,
        *,
        state: ControlState,
        bindings: Mapping[ControlAction, ControlEvent],
    ) -> tuple[RelevanceResultBundleStored, dict[str, Any], dict[str, Any]]:
        """Deep-verify one result, its predecessors and its review receipt."""

        result_binding = bindings.get(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW)
        entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
        decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
        proposal_binding = bindings.get(ControlAction.EXECUTE_RELEVANCE_PROPOSAL)
        if (
            result_binding is None
            or entry_binding is None
            or decision_binding is None
            or proposal_binding is None
        ):
            raise RelevanceResultBundleError("Bound Relevance result lacks exact predecessors")
        entry_bundle = self._relevance_entries.load(
            task_id=state.session.task_id,
            relevance_entry_id=str(entry_binding.child_result_id),
        )
        self._verify_current_relevance_runtime_identity(entry_bundle)
        decision_bundle = self._relevance_access.load_decision(
            entry_bundle=entry_bundle,
        )
        proposal_bundle = self._relevance_proposals.load(
            task_id=state.session.task_id,
            bundle_id=str(proposal_binding.child_result_id),
        )
        result = self._relevance_results.load(
            task_id=state.session.task_id,
            result_id=str(result_binding.child_result_id),
        )
        review_intent = self._source_intent(state, result_binding)
        request, request_artifact = self._load_relevance_host_request(
            state=state,
            intent=review_intent,
        )
        receipt_artifact = result_binding.model_action_receipt_artifact
        if receipt_artifact is None:
            raise RelevanceResultBundleError("Bound Relevance result omitted its Host receipt")
        receipt_payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=receipt_artifact,
        )
        receipt, authoritative_receipt_artifact = self._model_actions.load_receipt(
            task_id=state.session.task_id,
            model_action_receipt_id=str(receipt_payload.get("model_action_receipt_id", "")),
        )
        expected_receipt = build_model_action_receipt(
            request=request,
            request_artifact=request_artifact,
            source_action_intent=review_intent,
            child_result_type="relevance_result_bundle",
            child_result_id=result.bundle["relevance_result_bundle_id"],
            child_artifact=result.artifact_index_artifact,
            stage_receipts=receipt["stage_receipts"],
            independence_predecessor=(proposal_bundle.bundle.proposal_host_assertion),
        )
        stage_receipt = dict(receipt["stage_receipts"][0])
        host_assertion = dict(result.bundle["review_host_assertion"])
        if (
            receipt != receipt_payload
            or authoritative_receipt_artifact != receipt_artifact
            or expected_receipt != receipt
            or result_binding.child_result_type != "relevance_result_bundle"
            or result_binding.child_result_id != result.bundle["relevance_result_bundle_id"]
            or result_binding.child_artifact != result.artifact_index_artifact
            or result.bundle["relevance_entry_id"] != entry_bundle.entry.relevance_entry_id
            or result.bundle["relevance_access_decision_id"]
            != decision_bundle.decision.relevance_access_decision_id
            or result.bundle["relevance_proposal_bundle_id"]
            != proposal_bundle.bundle.relevance_proposal_bundle_id
            or result.bundle["review_model_action_request_id"] != request["model_action_request_id"]
            or result.bundle["review_model_action_request_artifact"] != request_artifact
            or any(stage_receipt.get(key) != value for key, value in host_assertion.items())
        ):
            raise RelevanceResultBundleError(
                "Bound Relevance result bundle or Host receipt drifted"
            )
        return result, receipt, dict(receipt_artifact)

    def _host_context_packet(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        action_context: Mapping[str, Any],
    ) -> dict[str, Any]:
        if action is ControlAction.DECOMPOSE:
            dispatch = action_context["dispatch"]
            dispatch_payload = dispatch.to_dict()
            dispatch_payload["suggested_playbooks"] = []
            return {
                "schema_version": "0.1.0",
                "task_id": state.session.task_id,
                "control_session_id": state.session.control_session_id,
                "action_type": action.value,
                "normalized_request": state.session.normalized_request,
                "input_mode": state.session.input_mode,
                "conversation_context": state.session.conversation_context,
                "dispatch": dispatch_payload,
                "semantic_dispatch_classification_artifact": action_context[
                    "semantic_dispatch_classification_artifact"
                ],
                "suggested_playbook_families_are_advisory": True,
                "playbook_registry_sha256": (self._capability_registry.playbook_registry_sha256),
            }
        if action is ControlAction.AUTHOR_EVIDENCE_ENTRY:
            decomposition = action_context["decomposition"]
            retrieval = action_context["capability_retrieval"]
            eligible_lanes = action_context["evidence_entry_eligible_lanes"]
            return {
                "schema_version": "0.2.0",
                "task_id": state.session.task_id,
                "control_session_id": state.session.control_session_id,
                "action_type": action.value,
                "source_decomposition_bundle_id": (decomposition.decomposition_bundle_id),
                "source_decomposition_bundle_artifact": dict(decomposition.artifact_index_artifact),
                "research_intent": dict(decomposition.intent),
                "research_question_graph": dict(decomposition.question_graph),
                "scientific_review": dict(decomposition.scientific_review),
                "capability_retrieval": retrieval.to_dict(),
                "evidence_entry_eligible_lanes": [lane.to_dict() for lane in eligible_lanes],
                **{
                    key: value
                    for key, value in action_context["intent_payload"].items()
                    if key == "route_a_assessment"
                },
                "registry_identities": self._host_registry_identities(action),
                "full_scope_claim": False,
                "network_execution_authorized": False,
                "terminal_after_adoption": ("EVIDENCE_ENTRY_RESEARCHER_DECISION_REQUIRED"),
            }
        if action is not ControlAction.FOCUS_SELECT:
            raise ResearchTaskCoordinatorActionError("Unsupported Host Context Packet action")
        decomposition = action_context["decomposition"]
        source_graph = research_question_graph_from_payload(decomposition.question_graph)
        source_review = scientific_review_from_payload(decomposition.scientific_review)
        retrieval = CapabilityRetriever(self._capability_registry).retrieve(
            source_graph,
            source_review,
        )
        runtime_eligible = focused_plan_runtime_eligible_selections(
            retrieval,
            self._workflow_registry,
            research_intent=source_graph.intent,
            capability_registry=self._capability_registry,
        )
        return {
            "schema_version": "0.1.0",
            "task_id": state.session.task_id,
            "control_session_id": state.session.control_session_id,
            "action_type": action.value,
            "source_decomposition_bundle_id": (decomposition.decomposition_bundle_id),
            "source_decomposition_bundle_artifact": dict(decomposition.artifact_index_artifact),
            "research_intent": dict(decomposition.intent),
            "research_question_graph": dict(decomposition.question_graph),
            "scientific_review": dict(decomposition.scientific_review),
            "capability_retrieval": retrieval.to_dict(),
            "runtime_eligible_selections": [dict(item) for item in runtime_eligible],
            "registry_identities": self._host_registry_identities(),
        }

    def _host_registry_identities(
        self,
        action: ControlAction | None = None,
    ) -> dict[str, str]:
        workflows = [
            {
                "cli_name": registration.cli_name,
                "workflow_id": registration.workflow_id,
                "workflow_version": registration.workflow_version,
                "capability_id": registration.capability_id,
                "capability_version": registration.capability_version,
                "adapter": registration.adapter,
            }
            for registration in (
                self._workflow_registry.by_cli_name(cli_name)
                for cli_name in self._workflow_registry.cli_names()
            )
        ]
        identities = {
            "playbook_registry": (self._capability_registry.playbook_registry_sha256),
            "capability_registry": self._capability_registry.registry_sha256,
            "selection_policy_registry": (
                self._capability_registry.selection_policy_registry_sha256
            ),
            "analysis_workflow_registry": _payload_sha256({"analysis_workflows": workflows}),
        }
        if action is ControlAction.AUTHOR_EVIDENCE_ENTRY:
            identities["evidence_runtime_registry"] = (
                self._evidence_runtime_registry.registry_sha256
            )
        return identities

    def _preexisting_host_result_ids(
        self,
        *,
        task_id: str,
        action: ControlAction,
    ) -> tuple[str, ...]:
        if action is ControlAction.DECOMPOSE:
            root = self._runs_root / task_id / "decomposition"
            if not root.exists():
                return ()
            result_ids: list[str] = []
            for path in sorted(root.iterdir()):
                if not DECOMPOSITION_BUNDLE_ID_PATTERN.fullmatch(path.name):
                    continue
                bundle = self._decompositions.load(
                    task_id=task_id,
                    decomposition_bundle_id=path.name,
                )
                result_ids.append(str(bundle.decomposition_bundle_id))
            return tuple(result_ids)
        if action is ControlAction.AUTHOR_EVIDENCE_ENTRY:
            root = self._runs_root / task_id / "evidence_entries"
            if not root.exists():
                return ()
            result_ids = []
            for path in sorted(root.iterdir()):
                if not re.fullmatch(r"evidence_entry_[0-9a-f]{16}", path.name):
                    continue
                bundle = self._evidence_entries.load(
                    task_id=task_id,
                    evidence_entry_bundle_id=path.name,
                )
                result_ids.append(bundle.evidence_entry_bundle_id)
            return tuple(result_ids)
        if action is not ControlAction.FOCUS_SELECT:
            raise ResearchTaskCoordinatorActionError("Unsupported Host result snapshot action")
        root = self._runs_root / task_id / "focused_plan_candidates"
        if not root.exists():
            return ()
        result_ids = []
        for candidate_path in sorted(root.iterdir()):
            if not FOCUSED_PLAN_CANDIDATE_ID_PATTERN.fullmatch(candidate_path.name):
                continue
            self._focused_entries.load_candidate(
                task_id=task_id,
                focused_plan_candidate_id=candidate_path.name,
            )
            reviews_root = candidate_path / "reviews"
            if not reviews_root.exists():
                continue
            for review_path in sorted(reviews_root.iterdir()):
                if not FOCUSED_PLAN_REVIEW_RECEIPT_ID_PATTERN.fullmatch(review_path.name):
                    continue
                bundle = self._focused_entries.load_review(
                    task_id=task_id,
                    focused_plan_candidate_id=candidate_path.name,
                    focused_plan_review_receipt_id=review_path.name,
                )
                result_ids.append(str(bundle.focused_plan_review_receipt_id))
        return tuple(result_ids)

    def _host_prepare_result(
        self,
        *,
        state: ControlState,
        intent: ControlEvent,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
        context_packet: Mapping[str, Any],
    ) -> dict[str, Any]:
        source_binding = build_host_model_action_source_binding(
            request=request,
            request_artifact=request_artifact,
            source_action_intent=intent,
        )
        return {
            "schema_version": request["schema_version"],
            "status": "MODEL_ACTION_REQUEST_PREPARED",
            "task_id": state.session.task_id,
            "control_revision": state.control_revision,
            "action_type": intent.action_type.value,
            "action_key_sha256": intent.action_key_sha256,
            "child_attempt_label": intent.child_attempt_label,
            "model_action_request": dict(request),
            "model_action_request_artifact": dict(request_artifact),
            "host_model_action_source_binding": source_binding,
            "context_packet": dict(context_packet),
            "expected_stage_names": list(request["expected_stage_names"]),
            "instructions": (
                "Use the existing Host tools in the declared stage order, propagate the "
                "exact source binding, then submit the final child ID and complete stage receipts."
            ),
        }

    def _verify_current_host_request_context(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        request: Mapping[str, Any],
    ) -> dict[str, Any]:
        action_context = self._action_context(
            state,
            action=action,
            decision_payload=None,
        )
        context_packet = self._host_context_packet(
            state=state,
            action=action,
            action_context=action_context,
        )
        predecessor = (
            action_context["decomposition"].artifact_index_artifact
            if action
            in {
                ControlAction.FOCUS_SELECT,
                ControlAction.AUTHOR_EVIDENCE_ENTRY,
            }
            else action_context["semantic_dispatch_classification_artifact"]
        )
        if (
            request.get("context_payload_sha256") != _payload_sha256(context_packet)
            or request.get("registry_identities") != self._host_registry_identities(action)
            or request.get("action_predecessor_artifact") != predecessor
            or request.get("control_session_id") != state.session.control_session_id
            or request.get("control_session_request_sha256") != state.session.request_sha256
        ):
            raise ModelActionHandoffError(
                "Prepared Host request no longer matches its authoritative context"
            )
        return context_packet

    def _load_host_child(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        child_result_id: str,
        expected_source_binding: Mapping[str, Any],
    ) -> dict[str, Any]:
        if action is ControlAction.DECOMPOSE:
            bundle = self._decompositions.load(
                task_id=state.session.task_id,
                decomposition_bundle_id=child_result_id,
            )
            if (
                bundle.source_type is not DecompositionBundleSourceType.CODEX_HOST_HANDOFF
                or bundle.host_model_action_source_binding != dict(expected_source_binding)
                or bundle.intent.get("raw_text") != state.session.normalized_request
            ):
                raise ModelActionHandoffError(
                    "Decomposition child does not bind the prepared Host attempt"
                )
            return {
                "child_result_type": "task_decomposition_bundle",
                "child_result_id": bundle.decomposition_bundle_id,
                "child_artifact": bundle.artifact_index_artifact,
                "authoritative_stage_chain": (
                    {
                        "stage_name": "Intent",
                        "host_tool_name": "get_question_candidates",
                        "source_payload_sha256": None,
                        "structured_result_sha256": _payload_sha256(bundle.intent),
                    },
                    {
                        "stage_name": "QuestionGraph",
                        "host_tool_name": "finalize_scientific_decomposition",
                        "source_payload_sha256": _payload_sha256(
                            {
                                "research_intent": bundle.intent,
                                "predecessor_result_sha256": _payload_sha256(bundle.intent),
                            }
                        ),
                        "structured_result_sha256": _payload_sha256(bundle.question_graph),
                    },
                    {
                        "stage_name": "ScientificReview",
                        "host_tool_name": "persist_task_decomposition_bundle",
                        "source_payload_sha256": _payload_sha256(
                            {
                                "research_question_graph": bundle.question_graph,
                                "predecessor_result_sha256": _payload_sha256(bundle.question_graph),
                            }
                        ),
                        "structured_result_sha256": (bundle.artifact_index_artifact["sha256"]),
                    },
                ),
            }
        if action is ControlAction.AUTHOR_EVIDENCE_ENTRY:
            bundle = self._evidence_entries.load(
                task_id=state.session.task_id,
                evidence_entry_bundle_id=child_result_id,
            )
            self._verify_current_evidence_entry_bundle(
                state=state,
                bundle=bundle,
                expected_source_binding=expected_source_binding,
            )
            candidate_artifact = bundle.manifest["candidate_artifact"]
            return {
                "child_result_type": "evidence_entry_bundle",
                "child_result_id": bundle.evidence_entry_bundle_id,
                "child_artifact": bundle.artifact_index_artifact,
                "authoritative_stage_chain": (
                    {
                        "stage_name": "EvidenceEntryCandidate",
                        "host_tool_name": "propose_evidence_entry",
                        "source_payload_sha256": None,
                        "structured_result_sha256": candidate_artifact["sha256"],
                    },
                    {
                        "stage_name": "EvidenceEntryScientificReview",
                        "host_tool_name": "finalize_evidence_entry_review",
                        "source_payload_sha256": candidate_artifact["sha256"],
                        "structured_result_sha256": (bundle.artifact_index_artifact["sha256"]),
                    },
                ),
            }
        if action is not ControlAction.FOCUS_SELECT:
            raise ResearchTaskCoordinatorActionError("Unsupported Host child action")
        if not FOCUSED_PLAN_REVIEW_RECEIPT_ID_PATTERN.fullmatch(child_result_id):
            raise ModelActionHandoffError("Focused Host child ID is invalid")
        root = self._runs_root / state.session.task_id / "focused_plan_candidates"
        if not root.exists():
            raise ModelActionHandoffError("Focused Host child is unavailable")
        matches = []
        for candidate_path in sorted(root.iterdir()):
            if not FOCUSED_PLAN_CANDIDATE_ID_PATTERN.fullmatch(candidate_path.name):
                continue
            review_path = candidate_path / "reviews" / child_result_id
            if not review_path.exists():
                continue
            review = self._focused_entries.load_review(
                task_id=state.session.task_id,
                focused_plan_candidate_id=candidate_path.name,
                focused_plan_review_receipt_id=child_result_id,
            )
            candidate = self._focused_entries.load_candidate(
                task_id=state.session.task_id,
                focused_plan_candidate_id=candidate_path.name,
            ).candidate
            if candidate.host_model_action_source_binding != dict(
                expected_source_binding
            ) or review.review_receipt.host_model_action_source_binding != dict(
                expected_source_binding
            ):
                raise ModelActionHandoffError(
                    "Focused child does not bind the prepared Host attempt"
                )
            matches.append(review)
        if len(matches) != 1:
            raise ModelActionHandoffError("Focused Host child ID is unavailable or ambiguous")
        review = matches[0]
        candidate = self._focused_entries.load_candidate(
            task_id=state.session.task_id,
            focused_plan_candidate_id=review.focused_plan_candidate_id,
        )
        return {
            "child_result_type": "focused_plan_review_bundle",
            "child_result_id": review.focused_plan_review_receipt_id,
            "child_artifact": review.artifact_index_artifact,
            "authoritative_stage_chain": (
                {
                    "stage_name": "FocusedSelection",
                    "host_tool_name": "propose_focused_plan",
                    "source_payload_sha256": None,
                    "structured_result_sha256": candidate.candidate_artifact["sha256"],
                },
                {
                    "stage_name": "FocusedScientificReview",
                    "host_tool_name": "finalize_focused_plan_review",
                    "source_payload_sha256": _payload_sha256(candidate.candidate.review_context()),
                    "structured_result_sha256": review.artifact_index_artifact["sha256"],
                },
            ),
        }

    @staticmethod
    def _verify_host_stage_receipts(
        *,
        request: Mapping[str, Any],
        child: Mapping[str, Any],
        stage_receipts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
    ) -> None:
        authoritative = tuple(child["authoritative_stage_chain"])
        if len(stage_receipts) != len(authoritative):
            raise ModelActionHandoffError(
                "Host stage receipt count differs from the authoritative child"
            )
        previous_result: str | None = None
        for index, (receipt, expected) in enumerate(
            zip(stage_receipts, authoritative, strict=True)
        ):
            expected_source = (
                request["context_payload_sha256"]
                if index == 0
                else expected["source_payload_sha256"]
            )
            comparisons = {
                "stage_name": (receipt.get("stage_name"), expected["stage_name"]),
                "host_tool_name": (
                    receipt.get("host_tool_name"),
                    expected["host_tool_name"],
                ),
                "host_bridge_contract_version": (
                    receipt.get("host_bridge_contract_version"),
                    ("m4f-0.1.0" if request["schema_version"] == "0.2.0" else "m4e-0.1.0"),
                ),
                "source_payload_sha256": (
                    receipt.get("source_payload_sha256"),
                    expected_source,
                ),
                "predecessor_result_sha256": (
                    receipt.get("predecessor_result_sha256"),
                    previous_result,
                ),
                "structured_result_sha256": (
                    receipt.get("structured_result_sha256"),
                    expected["structured_result_sha256"],
                ),
            }
            mismatches = [name for name, values in comparisons.items() if values[0] != values[1]]
            if mismatches:
                raise ModelActionHandoffError(
                    "Host stage receipt differs from the authoritative stage chain: "
                    f"{expected['stage_name']} fields {mismatches}"
                )
            previous_result = str(expected["structured_result_sha256"])

    def _replay_bound_host_adoption(
        self,
        *,
        state: ControlState,
        expected_control_revision: int,
        action: ControlAction,
        action_key_sha256: str,
        child_result_id: str,
        stage_receipts: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
    ) -> dict[str, Any]:
        intents = {
            event.event_id: event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_INTENT
            and event.schema_version
            == ("5.0.0" if action is ControlAction.AUTHOR_EVIDENCE_ENTRY else "4.0.0")
            and event.action_type is action
            and event.action_key_sha256 == action_key_sha256
        }
        pairs = [
            (intents[str(event.source_action_intent_event_id)], event)
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_BINDING
            and str(event.source_action_intent_event_id) in intents
            and event.child_result_id == child_result_id
        ]
        if len(pairs) != 1:
            raise ResearchTaskCoordinatorActionError("No exact bound Host adoption can be replayed")
        intent, binding = pairs[0]
        if expected_control_revision not in {
            intent.control_revision,
            state.control_revision,
        }:
            raise ResearchTaskCoordinatorActionError("Control revision is stale")
        request, request_artifact = self._load_host_request(
            state=state,
            intent=intent,
        )
        source_binding = build_host_model_action_source_binding(
            request=request,
            request_artifact=request_artifact,
            source_action_intent=intent,
        )
        child = self._load_host_child(
            state=state,
            action=action,
            child_result_id=child_result_id,
            expected_source_binding=source_binding,
        )
        self._verify_host_stage_receipts(
            request=request,
            child=child,
            stage_receipts=stage_receipts,
        )
        rebuilt_receipt = build_model_action_receipt(
            request=request,
            request_artifact=request_artifact,
            source_action_intent=intent,
            child_result_type=child["child_result_type"],
            child_result_id=child["child_result_id"],
            child_artifact=child["child_artifact"],
            stage_receipts=stage_receipts,
        )
        receipt_artifact = binding.model_action_receipt_artifact
        if receipt_artifact is None:
            raise ModelActionHandoffError("Host control binding omitted its receipt Artifact")
        receipt_payload = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=receipt_artifact,
        )
        receipt, authoritative_artifact = self._model_actions.load_receipt(
            task_id=state.session.task_id,
            model_action_receipt_id=str(receipt_payload.get("model_action_receipt_id", "")),
        )
        if (
            receipt != rebuilt_receipt
            or receipt_payload != receipt
            or authoritative_artifact != receipt_artifact
            or binding.child_result_type != child["child_result_type"]
            or binding.child_artifact != child["child_artifact"]
        ):
            raise ModelActionHandoffError("Host adoption replay differs from its immutable binding")
        return self._project_state(state)

    def _project_state(self, state: ControlState) -> dict[str, Any]:
        try:
            snapshot = self._inspect_verified_state(state)
            if state.session.coordinator_contract_version in M5_ROUTE_A_CONTRACT_VERSIONS:
                binding = self._bindings_by_action(state).get(ControlAction.DECOMPOSE)
                if binding is not None:
                    assessment = self._route_a_assessment(self._load_decomposition(state, binding))
                    # Derived from the existing immutable source, never a second state store.
                    snapshot["route_a_assessment"] = assessment.to_dict()
            return snapshot
        except _ChildArtifactVerificationError as error:
            return self._blocked(
                state,
                source="BOUND_CHILD_ARTIFACT",
                code="CHILD_ARTIFACT_VERIFICATION_FAILED",
                effect="No downstream action is allowed until the exact bound child is restored.",
                detail=str(error),
            )
        except SemanticDispatchBindingError as error:
            return self._blocked(
                state,
                source="SemanticDispatchClassificationStore",
                code="SEMANTIC_DISPATCH_BINDING_UNTRUSTED",
                effect="No decomposition or downstream route is allowed.",
                detail=str(error),
                phase=CoordinatorPhase.SESSION_DISPATCH,
            )
        except (
            EvidenceEntryCandidateError,
            EvidenceEntryEligibilityError,
            EvidenceEntryReviewError,
            EvidenceEntryBundleStoreError,
            EvidenceRuntimeRegistryError,
        ) as error:
            return self._blocked(
                state,
                source=type(error).__name__,
                code="EVIDENCE_ENTRY_ARTIFACT_UNTRUSTED",
                effect="No Evidence-entry adoption, network work, or downstream action is allowed.",
                detail=str(error),
                phase=CoordinatorPhase.EVIDENCE_ENTRY,
            )
        except (
            ClaimDirectionScreeningError,
            ExplicitClaimAccessError,
            ExplicitClaimBindingError,
            ManagedClaimDirectionError,
            ManagedExplicitClaimError,
            ManagedExplicitClaimResultError,
            RelevanceAccessError,
            RelevanceAttemptFailureTerminalError,
            RelevanceResultBundleError,
            RelevanceResultDecisionError,
            RelevanceRuntimeRegistryError,
            RelevanceScreeningEntryStoreError,
        ) as error:
            return self._blocked(
                state,
                source=type(error).__name__,
                code="RELEVANCE_AUTHORITY_UNTRUSTED",
                effect="No Relevance model access or downstream action is allowed.",
                detail=str(error),
                phase=CoordinatorPhase.RESEARCHER_DECISION,
            )
        except TaskDecompositionBundleStoreError as error:
            return self._blocked(
                state,
                source="TaskDecompositionBundleStore",
                code="DECOMPOSITION_BUNDLE_UNTRUSTED",
                effect="Focus selection and every downstream stage are blocked.",
                detail=str(error),
            )
        except FocusedPlanCompilationStoreError as error:
            return self._blocked(
                state,
                source="FocusedPlanStore",
                code="FOCUSED_PLAN_ARTIFACT_UNTRUSTED",
                effect="Researcher decision, Plan execution and reporting are blocked.",
                detail=str(error),
            )
        except ResearchPlanStoreError as error:
            return self._blocked(
                state,
                source="ResearchPlanStore",
                code="RESEARCH_PLAN_UNTRUSTED",
                effect="No task-completion or execution action is allowed.",
                detail=str(error),
            )
        except (CapabilityRegistryError, AnalysisWorkflowRegistryError) as error:
            return self._blocked(
                state,
                source=type(error).__name__,
                code="REGISTRY_VERIFICATION_FAILED",
                effect="Capability selection and every dependent action are blocked.",
                detail=str(error),
            )
        except FocusedPlanError as error:
            return self._blocked(
                state,
                source="FocusedPlanVerification",
                code="FOCUSED_PLAN_VERIFICATION_FAILED",
                effect="Focus selection and every downstream action are blocked.",
                detail=str(error),
            )
        except ResearchTaskCompletionStateError as error:
            return self._blocked(
                state,
                source="ResearchTaskCompletionStateResolver",
                code="TASK_COMPLETION_STATE_UNTRUSTED",
                effect="No E2n-E2q action is allowed.",
                detail=str(error),
            )
        except CoordinatorExecutionError as error:
            return self._blocked(
                state,
                source="WorkNodeExecutionRelease",
                code=error.code,
                effect="No M4b action is allowed until the execution release is trusted.",
                detail=str(error),
                phase=CoordinatorPhase.EXECUTION,
            )
        except CoordinatorOutcomeError as error:
            return self._blocked(
                state,
                source="ResearchTaskActionOutcome",
                code=error.code,
                effect="No M4b action is allowed until the outcome history is trusted.",
                detail=str(error),
                phase=CoordinatorPhase.EXECUTION,
            )
        except ModelActionHandoffError as error:
            return self._blocked(
                state,
                source="ResearchTaskModelActionStore",
                code="HOST_MODEL_ACTION_ARTIFACT_UNTRUSTED",
                effect="No Host result adoption or downstream action is allowed.",
                detail=str(error),
            )
        except ResearchTaskControlStoreError:
            raise
        except Exception as error:  # noqa: BLE001 - fail-closed product boundary
            return self._blocked(
                state,
                source=type(error).__name__,
                code="UNEXPECTED_CHILD_VERIFICATION_FAILURE",
                effect="All downstream actions are blocked pending engineering review.",
                detail=None,
            )

    def _action_context(
        self,
        state: ControlState,
        *,
        action: ControlAction,
        decision_payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if action is ControlAction.DECOMPOSE:
            request = self._dispatch_request(state)
            bindings = self._bindings_by_action(state)
            classification_binding = bindings.get(ControlAction.CLASSIFY_REQUEST)
            classification_artifact = None
            if classification_binding is not None:
                if classification_binding.child_result_type == "semantic_dispatch_failure_terminal":
                    self._load_semantic_dispatch_failure(
                        state,
                        classification_binding,
                    )
                    raise ResearchTaskCoordinatorActionError(
                        "Rejected semantic classification attempt cannot decompose"
                    )
                classification = self._load_semantic_dispatch_binding(
                    state,
                    classification_binding,
                )
                dispatch = self._dispatcher.dispatch_bound_assessment(
                    request,
                    classification.assessment,
                    minimum_automatic_decomposition_confidence=(
                        SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
                    ),
                )
                classification_artifact = classification.artifact_index_artifact
            else:
                dispatch = self._dispatcher.dispatch(request)
            if (
                dispatch.status is not DispatchStatus.ROUTED
                or not dispatch.requires_scientific_decomposition
            ):
                raise ResearchTaskCoordinatorActionError(
                    "Dispatcher does not authorize scientific decomposition"
                )
            return {
                "request": request,
                "dispatch": dispatch,
                "semantic_dispatch_classification_artifact": classification_artifact,
                "intent_payload": {
                    "control_session_id": state.session.control_session_id,
                    "dispatch": {
                        **dispatch.to_dict(),
                        "suggested_playbooks": [],
                    },
                    "semantic_dispatch_classification_artifact": (classification_artifact),
                    "playbook_registry_sha256": _playbook_registry_fingerprint(self._registry_path),
                    "request_sha256": state.session.request_sha256,
                },
            }

        bindings = self._bindings_by_action(state)
        try:
            decomposition_binding = bindings[ControlAction.DECOMPOSE]
        except KeyError as error:
            raise ResearchTaskCoordinatorActionError(
                "Action requires a bound decomposition predecessor"
            ) from error
        decomposition = self._load_decomposition(state, decomposition_binding)
        registry_identity = {
            "registry_version": self._capability_registry.registry_version,
            "capability_registry_sha256": (self._capability_registry.registry_sha256),
            "selection_policy_registry_sha256": (
                self._capability_registry.selection_policy_registry_sha256
            ),
            "playbook_registry_sha256": (self._capability_registry.playbook_registry_sha256),
            "analysis_workflows": [
                {
                    "cli_name": registration.cli_name,
                    "workflow_id": registration.workflow_id,
                    "workflow_version": registration.workflow_version,
                    "capability_id": registration.capability_id,
                    "capability_version": registration.capability_version,
                    "adapter": registration.adapter,
                }
                for registration in (
                    self._workflow_registry.by_cli_name(cli_name)
                    for cli_name in self._workflow_registry.cli_names()
                )
            ],
        }
        if action is ControlAction.AUTHOR_EVIDENCE_ENTRY:
            source_graph = research_question_graph_from_payload(decomposition.question_graph)
            source_review = scientific_review_from_payload(decomposition.scientific_review)
            retrieval = CapabilityRetriever(self._capability_registry).retrieve(
                source_graph,
                source_review,
            )
            eligible_lanes = evidence_entry_runtime_eligible_lanes(
                source_graph,
                source_review,
                retrieval,
                capability_registry=self._capability_registry,
                runtime_registry=self._evidence_runtime_registry,
            )
            route_a_payload = {}
            if state.session.coordinator_contract_version in M5_ROUTE_A_CONTRACT_VERSIONS:
                assessment = self._route_a_assessment(decomposition)
                if assessment.analysis_gaps:
                    eligible_lanes = tuple(
                        lane
                        for lane in eligible_lanes
                        if lane.node_id in assessment.independent_lane_ids
                    )
                route_a_payload = {"route_a_assessment": assessment.to_dict()}
            if not eligible_lanes:
                raise EvidenceEntryEligibilityError(
                    "No current exact Search-to-Citation lane is eligible"
                )
            return {
                "decomposition": decomposition,
                "research_question_graph": source_graph,
                "scientific_review": source_review,
                "capability_retrieval": retrieval,
                "evidence_entry_eligible_lanes": eligible_lanes,
                "intent_payload": {
                    **route_a_payload,
                    "decomposition_bundle_id": (decomposition.decomposition_bundle_id),
                    "decomposition_artifact_sha256": (
                        decomposition.artifact_index_artifact["sha256"]
                    ),
                    "capability_retrieval_sha256": _payload_sha256(retrieval.to_dict()),
                    "eligible_lanes_sha256": _payload_sha256(
                        {"lanes": [lane.to_dict() for lane in eligible_lanes]}
                    ),
                    "registry_identity": {
                        **registry_identity,
                        "evidence_runtime_registry_sha256": (
                            self._evidence_runtime_registry.registry_sha256
                        ),
                    },
                },
            }
        if action is ControlAction.FOCUS_SELECT:
            return {
                "decomposition": decomposition,
                "intent_payload": {
                    "decomposition_bundle_id": decomposition.decomposition_bundle_id,
                    "decomposition_artifact_sha256": (
                        decomposition.artifact_index_artifact["sha256"]
                    ),
                    "registry_identity": registry_identity,
                },
            }

        if decision_payload is None:
            raise ResearchTaskCoordinatorActionError(
                "Focused compilation requires a researcher decision"
            )
        try:
            review_binding = bindings[ControlAction.FOCUS_SELECT]
        except KeyError as error:
            raise ResearchTaskCoordinatorActionError(
                "Focused compilation requires a bound focused review"
            ) from error
        review = self._load_focused_review(state, review_binding)
        candidate = self._focused_entries.load_candidate(
            task_id=state.session.task_id,
            focused_plan_candidate_id=review.focused_plan_candidate_id,
        ).candidate
        _validate_focused_decision_against_candidate(
            decision_payload,
            candidate=candidate,
        )
        return {
            "decomposition": decomposition,
            "focused_review": review,
            "focused_candidate": candidate,
            "researcher_decision": decision_payload,
            "intent_payload": {
                "focused_plan_candidate_id": review.focused_plan_candidate_id,
                "focused_plan_review_receipt_id": (review.focused_plan_review_receipt_id),
                "registry_identity": registry_identity,
                "researcher_decision": decision_payload,
            },
        }

    def _run_action(
        self,
        *,
        state: ControlState,
        action: ControlAction,
        intent: ControlEvent,
        action_context: Mapping[str, Any],
        provider_config: OpenAIProviderConfig | None,
        decision_recorded_at_utc: str | None,
    ) -> dict[str, Any]:
        attempt_label = str(intent.child_attempt_label)
        task_id = state.session.task_id
        if action is ControlAction.DECOMPOSE:
            if provider_config is None:
                raise ResearchTaskCoordinatorActionError(
                    "DECOMPOSE requires Provider configuration"
                )
            result = self._decomposition_orchestrator_factory(
                runs_root=self._runs_root,
                registry_path=self._registry_path,
            ).run(
                request=action_context["request"],
                dispatch=action_context["dispatch"],
                task_id=task_id,
                attempt_label=attempt_label,
                config=provider_config,
            )
            if result.get("status") != "OPENAI_DECOMPOSITION_COMPLETED":
                return {
                    "source": "OpenAIDecompositionOrchestrator",
                    "stopped_status": str(result.get("status") or "UNKNOWN_STATUS"),
                    "instructions": str(result.get("instructions") or ""),
                }
            bundle_summary = result.get("decomposition_bundle")
            if not isinstance(bundle_summary, Mapping):
                raise OpenAIDecompositionOrchestrationError(
                    "Completed decomposition omitted its bundle"
                )
            bundle_id = _required_action_string(
                bundle_summary,
                "decomposition_bundle_id",
            )
            bundle = self._decompositions.load(
                task_id=task_id,
                decomposition_bundle_id=bundle_id,
            )
            return {
                "child_result_type": "task_decomposition_bundle",
                "child_result_id": bundle.decomposition_bundle_id,
                "child_artifact": bundle.artifact_index_artifact,
            }

        if action is ControlAction.FOCUS_SELECT:
            if provider_config is None:
                raise ResearchTaskCoordinatorActionError(
                    "FOCUS_SELECT requires Provider configuration"
                )
            decomposition = action_context["decomposition"]
            result = self._focused_orchestrator_factory(
                runs_root=self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).run(
                task_id=task_id,
                decomposition_bundle_id=decomposition.decomposition_bundle_id,
                attempt_label=attempt_label,
                config=provider_config,
            )
            if result.get("status") != "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED":
                return {
                    "source": "OpenAIFocusedPlanOrchestrator",
                    "stopped_status": str(result.get("status") or "UNKNOWN_STATUS"),
                    "instructions": str(result.get("instructions") or ""),
                }
            candidate_id = _required_action_string(
                result,
                "focused_plan_candidate_id",
            )
            review_id = _required_action_string(
                result,
                "focused_plan_review_receipt_id",
            )
            review = self._focused_entries.load_review(
                task_id=task_id,
                focused_plan_candidate_id=candidate_id,
                focused_plan_review_receipt_id=review_id,
            )
            return {
                "child_result_type": "focused_plan_review_bundle",
                "child_result_id": review.focused_plan_review_receipt_id,
                "child_artifact": review.artifact_index_artifact,
            }

        if decision_recorded_at_utc is None:
            raise ResearchTaskCoordinatorActionError(
                "Focused compilation is missing its fixed decision time"
            )
        try:
            decision_time = datetime.fromisoformat(decision_recorded_at_utc)
        except ValueError as error:
            raise ResearchTaskCoordinatorActionError(
                "Focused compilation decision time is invalid"
            ) from error
        review = action_context["focused_review"]
        decision = action_context["researcher_decision"]
        result = FocusedPlanCompiler(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            now=lambda: decision_time,
        ).finalize(
            candidate=action_context["focused_candidate"],
            review_receipt=review.review_receipt,
            **_focused_researcher_decision_kwargs(decision),
        )
        bundle = self._focused_compilations.persist(result)
        bundle = self._focused_compilations.verify_current(bundle)
        return {
            "child_result_type": "focused_plan_compilation_bundle",
            "child_result_id": bundle.focused_plan_compilation_id,
            "child_artifact": bundle.artifact_index_artifact,
        }

    @staticmethod
    def _dispatch_request(state: ControlState) -> DispatchRequest:
        return DispatchRequest(
            raw_text=state.session.normalized_request,
            input_mode=InputMode(state.session.input_mode),
            context=ConversationContext(state.session.conversation_context),
        )

    def _inspect_verified_state(self, state: ControlState) -> dict[str, Any]:
        self._verify_m4b_outcome_history(state)
        bindings = self._bindings_by_action(state)
        decomposition = None
        if ControlAction.DECOMPOSE in bindings:
            decomposition = self._load_decomposition(
                state,
                bindings[ControlAction.DECOMPOSE],
            )
        if ControlAction.FOCUS_SELECT in bindings:
            if decomposition is None:
                raise TaskDecompositionBundleStoreError(
                    "Focused selection has no verified decomposition predecessor"
                )
            focused_review = self._load_focused_review(
                state,
                bindings[ControlAction.FOCUS_SELECT],
            )
        else:
            focused_review = None
        if state.pending_action_intent is not None:
            action = state.pending_action_intent.action_type
            if action is None:
                raise ResearchTaskControlStoreError(
                    "Pending control intent is missing its action type"
                )
            if state.pending_action_intent.schema_version == "11.0.0":
                if (
                    state.session.coordinator_contract_version
                    not in M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS
                    or action is not ControlAction.CLASSIFY_REQUEST
                ):
                    raise ResearchTaskControlStoreError(
                        "Pending semantic dispatch intent lacks its exact contract"
                    )
                request, _ = self._load_m5_model_request(
                    state=state,
                    intent=state.pending_action_intent,
                )
                context = self._m5_semantic_dispatch_context(state)
                if request["context_payload_sha256"] != _payload_sha256(context):
                    raise SemanticDispatchBindingError(
                        "Pending semantic dispatch context identity drifted"
                    )
                permissions = self._closed_permissions()
                permissions["control_adopt_dispatch_classification"] = True
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.SESSION_DISPATCH,
                    status="SEMANTIC_CLASSIFICATION_RESULT_REQUIRED",
                    next_action=ControlAction.CLASSIFY_REQUEST.value,
                    action_owner=ActionOwner.MODEL,
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=(),
                    instructions=(
                        "Adopt one exact five-field structured classification for the "
                        "prepared request. No tools or network access are authorized."
                    ),
                    next_action_context={
                        "action_key_sha256": (state.pending_action_intent.action_key_sha256),
                        "model_action_request_artifact": (
                            state.pending_action_intent.model_action_request_artifact
                        ),
                        "live_model_access_authorized": False,
                    },
                )
            if state.pending_action_intent.schema_version == "10.0.0":
                if (
                    state.session.coordinator_contract_version
                    not in M5_COORDINATOR_CONTRACT_VERSIONS
                    or action not in M5_F2_ACTIONS | M5_F3_ACTIONS | M5_F4_ACTIONS | M5_F5_ACTIONS
                ):
                    raise ResearchTaskControlStoreError(
                        "Pending M5 intent lacks its exact contract or focused review"
                    )
                if (state.session.coordinator_contract_version
                        == M5_EVIDENCE_COMPLETION_CONTRACT_VERSION):
                    entry_binding = bindings.get(ControlAction.AUTHOR_EVIDENCE_ENTRY)
                    if entry_binding is None:
                        raise ResearchTaskControlStoreError("Pending Evidence completion lacks its source")
                    self._load_evidence_entry(state, entry_binding)
                else:
                    focused_binding = bindings.get(ControlAction.COMPILE_FOCUSED_PLAN)
                    if focused_binding is None or focused_review is None:
                        raise FocusedPlanCompilationStoreError(
                            "Pending M5 intent lacks a focused compilation or review"
                        )
                    self._load_focused_compilation(
                        state,
                        focused_binding,
                        focused_review=focused_review,
                    )
                delegated = self._completion.discover(task_id=state.session.task_id)
                return self._project_m5_completion_state(state, delegated)
            if state.pending_action_intent.schema_version == "6.0.0":
                permissions = self._closed_permissions()
                context = {
                    "action_key_sha256": (state.pending_action_intent.action_key_sha256),
                    "evidence_entry_bundle_id": (
                        state.pending_action_intent.evidence_entry_bundle_id
                    ),
                    "evidence_network_decision_id": (
                        state.pending_action_intent.evidence_network_decision_id
                    ),
                    "evidence_network_attempt_id": (
                        state.pending_action_intent.evidence_network_attempt_id
                    ),
                    "evidence_attempt_generation": (
                        state.pending_action_intent.evidence_attempt_generation
                    ),
                    "evidence_execution_release_sha256": (
                        state.pending_action_intent.evidence_execution_release_sha256
                    ),
                }
                if action is ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS:
                    permissions["control_decide_evidence_network_access"] = True
                    return self._snapshot(
                        state,
                        phase=CoordinatorPhase.RESEARCHER_DECISION,
                        status="EVIDENCE_NETWORK_DECISION_RECOVERY_REQUIRED",
                        next_action=action.value,
                        action_owner=ActionOwner.RESEARCHER,
                        automatic_action_allowed=False,
                        permissions=permissions,
                        blockers=(),
                        instructions=(
                            "Replay only the exact researcher decision input; no network "
                            "request is authorized by this pending intent."
                        ),
                        next_action_context=context,
                    )
                if action is ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION:
                    permissions["control_resume_evidence_network_attempt"] = True
                    attempt_state = "EXECUTION_INTENT_DURABLE"
                    attempt_id = state.pending_action_intent.evidence_network_attempt_id
                    if attempt_id is not None:
                        target = (
                            self._runs_root
                            / state.session.task_id
                            / "evidence_network_attempts"
                            / attempt_id
                        )
                        try:
                            target.lstat()
                        except FileNotFoundError:
                            attempt = None
                        else:
                            attempt = self._evidence_network_attempts.load(
                                task_id=state.session.task_id,
                                attempt_id=attempt_id,
                            )
                        if attempt is not None and attempt.events:
                            attempt_state = attempt.events[-1].event_type.value
                    return self._snapshot(
                        state,
                        phase=CoordinatorPhase.EXECUTION,
                        status=(
                            "EVIDENCE_NETWORK_OUTCOME_UNKNOWN"
                            if attempt_state.endswith("REQUEST_STARTED")
                            else "EVIDENCE_NETWORK_EXECUTION_RECOVERY_REQUIRED"
                        ),
                        next_action=("RESUME_EVIDENCE_NETWORK_ATTEMPT"),
                        action_owner=ActionOwner.RESEARCHER,
                        automatic_action_allowed=False,
                        permissions=permissions,
                        blockers=(
                            {
                                "source": "EvidenceNetworkAttempt",
                                "code": attempt_state,
                                "downstream_effect": (
                                    "Only exact result adoption or an explicit repeat "
                                    "authorization may advance this attempt."
                                ),
                            },
                        ),
                        instructions=(
                            "Resume this exact action key. If the last request has no "
                            "attributable result, automatic repeat remains disabled."
                        ),
                        next_action_context=context,
                    )
                raise ResearchTaskControlStoreError("Pending control v6 action is unsupported")
            if state.pending_action_intent.schema_version == "7.0.0":
                if action not in {
                    ControlAction.PREPARE_RELEVANCE_ENTRY,
                    ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS,
                    ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
                    ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                    ControlAction.DECIDE_RELEVANCE_RESULT,
                    ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
                    ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS,
                    ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                    ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT,
                }:
                    raise ResearchTaskControlStoreError(
                        "Pending task-facing Relevance action is not implemented"
                    )
                request: dict[str, Any] | None = None
                request_artifact: dict[str, Any] | None = None
                if action in {
                    ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                }:
                    request, request_artifact = self._load_relevance_host_request(
                        state=state,
                        intent=state.pending_action_intent,
                    )
                permissions = self._closed_permissions()
                permission = (
                    "control_prepare_relevance_entry"
                    if action is ControlAction.PREPARE_RELEVANCE_ENTRY
                    else (
                        "control_decide_relevance_model_access"
                        if action is ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS
                        else (
                            "control_cancel_relevance_model_access"
                            if action is ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS
                            else (
                                "control_adopt_relevance_proposal"
                                if action is ControlAction.EXECUTE_RELEVANCE_PROPOSAL
                                else (
                                    "control_adopt_relevance_scientific_review"
                                    if action is ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW
                                    else "control_decide_relevance_result"
                                )
                            )
                        )
                    )
                )
                permissions[permission] = True
                if action in {
                    ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                }:
                    permissions["control_record_relevance_attempt_failure"] = True
                return self._snapshot(
                    state,
                    phase=(
                        CoordinatorPhase.EVIDENCE_ENTRY
                        if action is ControlAction.PREPARE_RELEVANCE_ENTRY
                        else (
                            CoordinatorPhase.EXECUTION
                            if action
                            in {
                                ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                                ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                            }
                            else CoordinatorPhase.RESEARCHER_DECISION
                        )
                    ),
                    status={
                        ControlAction.PREPARE_RELEVANCE_ENTRY: (
                            "RELEVANCE_ENTRY_RECOVERY_REQUIRED"
                        ),
                        ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS: (
                            "RELEVANCE_MODEL_ACCESS_DECISION_RECOVERY_REQUIRED"
                        ),
                        ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS: (
                            "RELEVANCE_MODEL_ACCESS_CANCELLATION_RECOVERY_REQUIRED"
                        ),
                        ControlAction.EXECUTE_RELEVANCE_PROPOSAL: (
                            "RELEVANCE_PROPOSAL_MODEL_RESULT_REQUIRED"
                        ),
                        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW: (
                            "RELEVANCE_SCIENTIFIC_REVIEW_MODEL_RESULT_REQUIRED"
                        ),
                        ControlAction.DECIDE_RELEVANCE_RESULT: (
                            "RELEVANCE_RESULT_DECISION_RECOVERY_REQUIRED"
                        ),
                    }[action],
                    next_action=action.value,
                    action_owner=(
                        ActionOwner.MODEL
                        if action
                        in {
                            ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                            ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                        }
                        else ActionOwner.RUNTIME
                    ),
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=(),
                    instructions=(
                        "Resume only this exact Relevance action. No model call is "
                        "authorized by an unbound intent."
                    ),
                    next_action_context={
                        "action_key_sha256": (state.pending_action_intent.action_key_sha256),
                        "model_access_authorized": action
                        in {
                            ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                            ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                        },
                        "release_consumed": action
                        in {
                            ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                            ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                        },
                        "model_action_request_artifact": (request_artifact),
                        "model_action_request_id": (
                            request["model_action_request_id"] if request is not None else None
                        ),
                        "failure_confirmations": (
                            list(RELEVANCE_FAILURE_CONFIRMATIONS) if request is not None else None
                        ),
                    },
                )
            if state.pending_action_intent.schema_version == "9.0.0":
                if action not in {
                    ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY,
                    ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS,
                    ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS,
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                    ControlAction.DECIDE_CLAIM_DIRECTION_RESULT,
                    *M5_F2_ACTIONS,
                }:
                    raise ResearchTaskControlStoreError(
                        "Pending task-facing Claim Direction action is unsupported"
                    )
                permissions = self._closed_permissions()
                permission = {
                    ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY: (
                        "control_prepare_claim_direction_entry"
                    ),
                    ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS: (
                        "control_decide_claim_direction_model_access"
                    ),
                    ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS: (
                        "control_cancel_claim_direction_model_access"
                    ),
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL: (
                        "control_adopt_claim_direction_batch_proposal"
                    ),
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW: (
                        "control_adopt_claim_direction_batch_review"
                    ),
                    ControlAction.DECIDE_CLAIM_DIRECTION_RESULT: (
                        "control_decide_claim_direction_result"
                    ),
                }[action]
                permissions[permission] = True
                if action in {
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                }:
                    permissions["control_record_claim_direction_attempt_failure"] = True
                return self._snapshot(
                    state,
                    phase=(
                        CoordinatorPhase.EXECUTION
                        if action
                        in {
                            ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                            ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                        }
                        else CoordinatorPhase.RESEARCHER_DECISION
                    ),
                    status={
                        ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY: (
                            "CLAIM_DIRECTION_ENTRY_RECOVERY_REQUIRED"
                        ),
                        ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS: (
                            "CLAIM_DIRECTION_MODEL_ACCESS_DECISION_RECOVERY_REQUIRED"
                        ),
                        ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS: (
                            "CLAIM_DIRECTION_MODEL_ACCESS_CANCELLATION_RECOVERY_REQUIRED"
                        ),
                        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL: (
                            "CLAIM_DIRECTION_PROPOSAL_MODEL_RESULT_REQUIRED"
                        ),
                        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW: (
                            "CLAIM_DIRECTION_REVIEW_MODEL_RESULT_REQUIRED"
                        ),
                        ControlAction.DECIDE_CLAIM_DIRECTION_RESULT: (
                            "CLAIM_DIRECTION_RESULT_DECISION_RECOVERY_REQUIRED"
                        ),
                    }[action],
                    next_action=action.value,
                    action_owner=(
                        ActionOwner.MODEL
                        if action
                        in {
                            ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                            ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                        }
                        else (
                            ActionOwner.RUNTIME
                            if action is ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY
                            else ActionOwner.RESEARCHER
                        )
                    ),
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=(),
                    instructions=(
                        "Resume only this exact Claim Direction action. No new model "
                        "call is authorized by an unbound intent."
                    ),
                    next_action_context={
                        "action_key_sha256": (state.pending_action_intent.action_key_sha256),
                        "claim_direction_entry_id": (
                            state.pending_action_intent.claim_direction_entry_id
                        ),
                        "inner_workflow_ids_sha256": (
                            state.pending_action_intent.claim_direction_inner_workflow_ids_sha256
                        ),
                        "batch_digest": (state.pending_action_intent.claim_direction_batch_digest),
                    },
                )
            if state.pending_action_intent.schema_version == "8.0.0":
                if action not in {
                    ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
                    ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS,
                    ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                    ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT,
                }:
                    raise ResearchTaskControlStoreError(
                        "Pending task-facing Explicit Claim action is unsupported"
                    )
                permissions = self._closed_permissions()
                permission = {
                    ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY: (
                        "control_prepare_explicit_claim_entry"
                    ),
                    ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS: (
                        "control_decide_explicit_claim_model_access"
                    ),
                    ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS: (
                        "control_cancel_explicit_claim_model_access"
                    ),
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: (
                        "control_adopt_explicit_claim_proposal"
                    ),
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: (
                        "control_adopt_explicit_claim_formulation_review"
                    ),
                    ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT: (
                        "control_decide_explicit_claim_result"
                    ),
                }[action]
                permissions[permission] = True
                if action in {
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                }:
                    permissions["control_record_explicit_claim_attempt_failure"] = True
                return self._snapshot(
                    state,
                    phase=(
                        CoordinatorPhase.EXECUTION
                        if action
                        in {
                            ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                            ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                        }
                        else CoordinatorPhase.RESEARCHER_DECISION
                    ),
                    status={
                        ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY: (
                            "EXPLICIT_CLAIM_ENTRY_RECOVERY_REQUIRED"
                        ),
                        ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS: (
                            "EXPLICIT_CLAIM_MODEL_ACCESS_DECISION_RECOVERY_REQUIRED"
                        ),
                        ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS: (
                            "EXPLICIT_CLAIM_MODEL_ACCESS_CANCELLATION_RECOVERY_REQUIRED"
                        ),
                        ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: (
                            "EXPLICIT_CLAIM_PROPOSAL_MODEL_RESULT_REQUIRED"
                        ),
                        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: (
                            "EXPLICIT_CLAIM_FORMULATION_REVIEW_MODEL_RESULT_REQUIRED"
                        ),
                        ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT: (
                            "EXPLICIT_CLAIM_RESULT_DECISION_RECOVERY_REQUIRED"
                        ),
                    }[action],
                    next_action=action.value,
                    action_owner=(
                        ActionOwner.MODEL
                        if action
                        in {
                            ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                            ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                        }
                        else ActionOwner.RUNTIME
                    ),
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=(),
                    instructions=(
                        "Resume only this exact Explicit Claim action. No new model "
                        "call is authorized by an unbound intent."
                    ),
                    next_action_context={
                        "action_key_sha256": (state.pending_action_intent.action_key_sha256),
                        "explicit_claim_entry_id": (
                            state.pending_action_intent.explicit_claim_entry_id
                        ),
                        "inner_explicit_claim_workflow_id": (
                            state.pending_action_intent.explicit_claim_inner_workflow_id
                        ),
                        "failure_confirmations": (
                            list(EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS)
                            if action
                            in {
                                ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                                ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                            }
                            else None
                        ),
                    },
                )
            if state.pending_action_intent.schema_version in {"4.0.0", "5.0.0"}:
                request, request_artifact = self._load_host_request(
                    state=state,
                    intent=state.pending_action_intent,
                )
                self._verify_current_host_request_context(
                    state=state,
                    action=action,
                    request=request,
                )
                permissions = self._closed_permissions()
                permission = (
                    "control_adopt_evidence_entry"
                    if state.pending_action_intent.schema_version == "5.0.0"
                    else "control_adopt_host_model_result"
                )
                permissions[permission] = True
                return self._snapshot(
                    state,
                    phase=self._phase_for_action(action),
                    status="MODEL_ACTION_RESULT_REQUIRED",
                    next_action=action.value,
                    action_owner=ActionOwner.MODEL,
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=(),
                    instructions=(
                        "Complete only the prepared Host stages and adopt an exact "
                        "attempt-bound child result. Ordinary Provider resume is disabled."
                    ),
                    next_action_context={
                        "action_key_sha256": (state.pending_action_intent.action_key_sha256),
                        "child_attempt_label": (state.pending_action_intent.child_attempt_label),
                        "model_executor_identity_sha256": (
                            state.pending_action_intent.model_executor_identity_sha256
                        ),
                        "model_action_request_id": request["model_action_request_id"],
                        "model_action_request_artifact": request_artifact,
                    },
                )
            permissions = self._closed_permissions()
            permissions["control_resume_interrupted_action"] = True
            is_post_bootstrap = state.pending_action_intent.schema_version in {
                "2.0.0",
                "3.0.0",
            }
            return self._snapshot(
                state,
                phase=self._phase_for_action(action),
                status="RECOVERY_REQUIRED",
                next_action=action.value,
                action_owner=ActionOwner.RUNTIME,
                automatic_action_allowed=not is_post_bootstrap,
                permissions=permissions,
                blockers=(
                    {
                        "source": "ResearchTaskControlStore",
                        "code": "UNMATCHED_ACTION_INTENT",
                        "downstream_effect": (
                            "Resume only the exact interrupted action. Recovery may "
                            "re-derive a terminal child stop; no other action becomes "
                            "available."
                        ),
                    },
                ),
                instructions=(
                    "Reconstruct and bind only the exact authoritative post-bootstrap child. "
                    "Do not invoke a workflow or review service again."
                    if is_post_bootstrap
                    else "Resume the exact pending action using its original payload and "
                    "Provider configuration identity. The result may be the same terminal "
                    "child stop; recovery never releases another action."
                ),
                next_action_context=(
                    {
                        "plan_id": state.pending_action_intent.plan_id,
                        "work_node_id": state.pending_action_intent.work_node_id,
                        "attempt_number": state.pending_action_intent.attempt_number,
                        "execution_release_sha256": (
                            state.pending_action_intent.execution_release_sha256
                        ),
                        "prior_outcome_id": (state.pending_action_intent.prior_outcome_id),
                    }
                    if is_post_bootstrap
                    else None
                ),
            )
        claim_direction_failure_bindings = [
            event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_BINDING
            and event.child_result_type == "claim_direction_attempt_failure_terminal"
        ]
        if claim_direction_failure_bindings:
            if len(claim_direction_failure_bindings) != 1:
                raise ClaimDirectionFailureTerminalError(
                    "Claim Direction task has ambiguous failure terminals"
                )
            terminal = self._load_bound_claim_direction_failure(
                state=state,
                binding=claim_direction_failure_bindings[0],
            )
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EXECUTION,
                status="CLAIM_DIRECTION_ATTEMPT_HARD_BLOCKED",
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(
                    {
                        "source": "ClaimDirectionAttemptFailureTerminal",
                        "code": terminal["failure_class"],
                        "downstream_effect": (
                            "This entry and attempt envelope cannot retry. A new plan and "
                            "contract require explicit researcher approval."
                        ),
                    },
                ),
                instructions=(
                    "Do not create a success receipt, Direction conclusion, Appraisal "
                    "successor, ClaimLedger record, or report from this failed Host action."
                ),
                delegated_state={
                    "failure_terminal": terminal,
                    "claim_direction_executed": False,
                    "can_prepare_evidence_appraisal_entry": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.DECIDE_CLAIM_DIRECTION_RESULT in bindings:
            review_binding = bindings.get(ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW)
            decision_binding = bindings[ControlAction.DECIDE_CLAIM_DIRECTION_RESULT]
            if review_binding is None:
                raise ManagedClaimDirectionResultError(
                    "Claim Direction decision lacks its ResultBundle"
                )
            result_bundle = self._claim_direction_results.load(
                task_id=state.session.task_id,
                bundle_id=str(review_binding.child_result_id),
            )
            decision_bundle = self._claim_direction_results.load_decision(
                result_bundle=result_bundle,
                decision_id=str(decision_binding.child_result_id),
            )
            decision = decision_bundle.decision
            if (
                decision_binding.child_result_type != "claim_direction_result_researcher_decision"
                or decision_binding.child_artifact != decision_bundle.decision_artifact
            ):
                raise ManagedClaimDirectionResultError(
                    "Claim Direction result decision binding drifted"
                )
            action = decision["action"]
            status = {
                "ACCEPT": "CLAIM_DIRECTION_RESULT_ACCEPTED",
                "ACCEPT_NO_ELIGIBLE_OUTPUT": ("CLAIM_DIRECTION_RESULT_ACCEPTED_NO_ELIGIBLE_OUTPUT"),
                "REJECT": "CLAIM_DIRECTION_RESULT_REJECTED",
            }[action]
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status=status,
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(),
                instructions=(
                    "The M4k researcher decision is final for this entry. ACCEPT only "
                    "permits future Appraisal entry preparation for the exact selected "
                    "claims; it does not run Appraisal or authorize ClaimLedger content."
                ),
                delegated_state={
                    "claim_direction_result_bundle": result_bundle.bundle,
                    "researcher_decision": decision,
                    "claim_direction_executed": True,
                    "can_prepare_evidence_appraisal_entry": decision[
                        "can_prepare_evidence_appraisal_entry"
                    ],
                    "accepted_for_appraisal_entry_preparation": decision[
                        "accepted_for_appraisal_entry_preparation"
                    ],
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW in bindings:
            review_binding = bindings[ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW]
            proposal_binding = bindings.get(ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL)
            if proposal_binding is None:
                raise ManagedClaimDirectionResultError(
                    "Claim Direction Result lacks its Proposal binding"
                )
            result_bundle = self._claim_direction_results.load(
                task_id=state.session.task_id,
                bundle_id=str(review_binding.child_result_id),
            )
            proposal_bundle = self._claim_direction_proposals.load(
                task_id=state.session.task_id,
                bundle_id=str(proposal_binding.child_result_id),
            )
            if (
                review_binding.child_result_type != "managed_claim_direction_result_bundle"
                or review_binding.child_artifact != result_bundle.artifact_index_artifact
                or review_binding.model_action_receipt_artifact is None
                or result_bundle.bundle["claim_direction_proposal_bundle_id"]
                != proposal_bundle.bundle["claim_direction_proposal_bundle_id"]
            ):
                raise ManagedClaimDirectionResultError(
                    "Claim Direction Result control binding drifted"
                )
            review_intent = self._source_intent(state, review_binding)
            request, request_artifact = self._load_claim_direction_host_request(
                state=state,
                intent=review_intent,
            )
            receipt_payload = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=review_binding.model_action_receipt_artifact,
            )
            receipt, receipt_artifact = self._model_actions.load_receipt(
                task_id=state.session.task_id,
                model_action_receipt_id=str(receipt_payload.get("model_action_receipt_id", "")),
            )
            expected_receipt = build_model_action_receipt(
                request=request,
                request_artifact=request_artifact,
                source_action_intent=review_intent,
                child_result_type="managed_claim_direction_result_bundle",
                child_result_id=str(result_bundle.bundle["claim_direction_result_bundle_id"]),
                child_artifact=result_bundle.artifact_index_artifact,
                stage_receipts=receipt["stage_receipts"],
                independence_predecessor=proposal_bundle.bundle["proposal_host_assertion"],
            )
            if (
                receipt != receipt_payload
                or receipt_artifact != review_binding.model_action_receipt_artifact
                or receipt != expected_receipt
            ):
                raise ManagedClaimDirectionResultError("Claim Direction Review receipt drifted")
            permissions = self._closed_permissions()
            permissions["control_decide_claim_direction_result"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="CLAIM_DIRECTION_RESULT_DECISION_REQUIRED",
                next_action=ControlAction.DECIDE_CLAIM_DIRECTION_RESULT.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Review the exact pair ordinal index, per-claim counts, blocked pairs, "
                    "position and tail distributions, and the abstract-only boundary. "
                    "No Appraisal or ClaimLedger action is authorized yet."
                ),
                delegated_state={
                    "claim_direction_result_bundle": result_bundle.bundle,
                    "review_receipt": receipt,
                    "claim_direction_executed": True,
                    "can_prepare_evidence_appraisal_entry": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL in bindings:
            proposal_binding = bindings[ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL]
            proposal_bundle = self._claim_direction_proposals.load(
                task_id=state.session.task_id,
                bundle_id=str(proposal_binding.child_result_id),
            )
            if (
                proposal_binding.child_result_type != "managed_claim_direction_proposal_bundle"
                or proposal_binding.child_artifact != proposal_bundle.artifact_index_artifact
                or proposal_binding.model_action_receipt_artifact is None
            ):
                raise ManagedClaimDirectionResultError(
                    "Claim Direction Proposal control binding drifted"
                )
            proposal_intent = self._source_intent(state, proposal_binding)
            request, request_artifact = self._load_claim_direction_host_request(
                state=state,
                intent=proposal_intent,
            )
            receipt_payload = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=proposal_binding.model_action_receipt_artifact,
            )
            receipt, receipt_artifact = self._model_actions.load_receipt(
                task_id=state.session.task_id,
                model_action_receipt_id=str(receipt_payload.get("model_action_receipt_id", "")),
            )
            expected_receipt = build_model_action_receipt(
                request=request,
                request_artifact=request_artifact,
                source_action_intent=proposal_intent,
                child_result_type="managed_claim_direction_proposal_bundle",
                child_result_id=str(proposal_bundle.bundle["claim_direction_proposal_bundle_id"]),
                child_artifact=proposal_bundle.artifact_index_artifact,
                stage_receipts=receipt["stage_receipts"],
            )
            if (
                receipt != receipt_payload
                or receipt_artifact != proposal_binding.model_action_receipt_artifact
                or receipt != expected_receipt
            ):
                raise ManagedClaimDirectionResultError("Claim Direction Proposal receipt drifted")
            permissions = self._closed_permissions()
            permissions["control_execute_claim_direction_batch_review"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EXECUTION,
                status="READY_FOR_CLAIM_DIRECTION_BATCH_REVIEW",
                next_action=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value,
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The whole Proposal batch and every inner deterministic check are bound. "
                    "Prepare one independently attributed Review attempt; Appraisal remains closed."
                ),
                delegated_state={
                    "claim_direction_proposal_bundle": proposal_bundle.bundle,
                    "proposal_receipt": receipt,
                    "proposal_attempts_started": proposal_bundle.bundle["successful_attempt_index"],
                    "review_attempts_started": 0,
                    "claim_direction_executed": False,
                    "can_prepare_evidence_appraisal_entry": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS in bindings:
            entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
            decision_binding = bindings.get(ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS)
            cancellation_binding = bindings[ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS]
            if entry_binding is None or decision_binding is None:
                raise ClaimDirectionAccessError(
                    "Claim Direction cancellation lacks its authority chain"
                )
            entry_bundle = self._claim_direction_entries.load(
                task_id=state.session.task_id,
                entry_id=str(entry_binding.child_result_id),
            )
            decision_bundle = self._claim_direction_access.load_decision(entry_bundle=entry_bundle)
            decision_intent = self._source_intent(state, decision_binding)
            capacity = self._claim_direction_access.capacity_projection(entry_bundle=entry_bundle)
            release = build_claim_direction_execution_release(
                entry_bundle=entry_bundle,
                capacity_projection=capacity,
                decision_bundle=decision_bundle,
                source_control_revision=decision_intent.control_revision,
                source_control_event_sha256=control_event_sha256(decision_intent),
            )
            release_bundle = self._claim_direction_access.load_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                release_id=str(release["claim_direction_execution_release_id"]),
            )
            cancellation_bundle = self._claim_direction_access.load_cancellation(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                release_bundle=release_bundle,
            )
            if (
                cancellation_binding.child_result_type
                != "claim_direction_model_access_cancellation"
                or cancellation_binding.child_result_id
                != cancellation_bundle.cancellation["claim_direction_access_cancellation_id"]
                or cancellation_binding.child_artifact != cancellation_bundle.cancellation_artifact
            ):
                raise ClaimDirectionAccessError(
                    "Claim Direction cancellation control binding drifted"
                )
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="CLAIM_DIRECTION_MODEL_ACCESS_CANCELLED",
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(),
                instructions=(
                    "The unconsumed Claim Direction release was cancelled. No model "
                    "attempt may start for this entry."
                ),
                delegated_state={
                    "decision": decision_bundle.decision,
                    "cancellation": cancellation_bundle.cancellation,
                    "model_access_authorized": False,
                    "release_cancelled": True,
                    "claim_direction_executed": False,
                    "can_prepare_evidence_appraisal_entry": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS in bindings:
            entry_binding = bindings.get(ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY)
            decision_binding = bindings[ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS]
            if entry_binding is None:
                raise ClaimDirectionAccessError("Claim Direction access decision lacks its entry")
            entry_bundle = self._claim_direction_entries.load(
                task_id=state.session.task_id,
                entry_id=str(entry_binding.child_result_id),
            )
            decision_bundle = self._claim_direction_access.load_decision(entry_bundle=entry_bundle)
            decision = decision_bundle.decision
            if (
                decision_binding.child_result_type != "claim_direction_model_access_decision"
                or decision_binding.child_result_id
                != decision["claim_direction_access_decision_id"]
                or decision_binding.child_artifact != decision_bundle.decision_artifact
            ):
                raise ClaimDirectionAccessError("Claim Direction access control binding drifted")
            if decision["action"] == "REJECT":
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.RESEARCHER_DECISION,
                    status="CLAIM_DIRECTION_MODEL_ACCESS_REJECTED",
                    next_action="NONE",
                    action_owner=ActionOwner.NONE,
                    automatic_action_allowed=False,
                    permissions=self._closed_permissions(),
                    blockers=(),
                    instructions=(
                        "The researcher rejected this Direction use. No claim, abstract "
                        "or Proposal may be sent to a model."
                    ),
                    delegated_state={
                        "decision": decision,
                        "model_access_authorized": False,
                        "claim_direction_executed": False,
                        "can_prepare_evidence_appraisal_entry": False,
                        "can_enter_claim_ledger": False,
                        "truth_assessed": False,
                    },
                )
            decision_intent = self._source_intent(state, decision_binding)
            capacity = self._claim_direction_access.capacity_projection(entry_bundle=entry_bundle)
            release = build_claim_direction_execution_release(
                entry_bundle=entry_bundle,
                capacity_projection=capacity,
                decision_bundle=decision_bundle,
                source_control_revision=decision_intent.control_revision,
                source_control_event_sha256=control_event_sha256(decision_intent),
            )
            release_bundle = self._claim_direction_access.load_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                release_id=str(release["claim_direction_execution_release_id"]),
            )
            if release_bundle.release != release:
                raise ClaimDirectionAccessError(
                    "Claim Direction execution release differs from authority"
                )
            permissions = self._closed_permissions()
            permissions["control_cancel_claim_direction_model_access"] = True
            permissions["control_execute_claim_direction_batch_proposal"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="READY_FOR_CLAIM_DIRECTION_BATCH_PROPOSAL",
                next_action=ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL.value,
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The researcher approved only this exact bounded batch. Prepare one "
                    "preauthorized Proposal attempt; Appraisal and ClaimLedger remain closed."
                ),
                delegated_state={
                    "entry": entry_bundle.entry,
                    "decision": decision,
                    "execution_release": release,
                    "model_access_authorized": True,
                    "proposal_attempts_started": 0,
                    "review_attempts_started": 0,
                    "claim_direction_executed": False,
                    "can_prepare_evidence_appraisal_entry": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY in bindings:
            entry_binding = bindings[ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY]
            entry_bundle = self._claim_direction_entries.load(
                task_id=state.session.task_id,
                entry_id=str(entry_binding.child_result_id),
            )
            if (
                entry_binding.child_result_type != "managed_claim_direction_entry"
                or entry_binding.child_artifact != entry_bundle.artifact_index_artifact
            ):
                raise ManagedClaimDirectionError("Bound Claim Direction entry drifted")
            capacity = self._claim_direction_access.capacity_projection(entry_bundle=entry_bundle)
            permissions = self._closed_permissions()
            permissions["control_decide_claim_direction_model_access"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="CLAIM_DIRECTION_MODEL_ACCESS_DECISION_REQUIRED",
                next_action=ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Review the exact claims, abstracts, pair count, batch-conditioning "
                    "warning and bounded model plan before authorizing Direction."
                ),
                delegated_state={
                    "claim_direction_entry": entry_bundle.entry,
                    "claim_direction_entry_artifact": (entry_bundle.artifact_index_artifact),
                    "capacity_projection": capacity,
                    "required_confirmations": list(CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS),
                    "available_host_runtime_contract_version": (
                        CLAIM_DIRECTION_HOST_RUNTIME_CONTRACT_VERSION
                    ),
                    "subscription_host_additional_confirmations": list(
                        CLAIM_DIRECTION_SUBSCRIPTION_HOST_CONFIRMATIONS
                    ),
                    "claim_direction_prepared": True,
                    "model_access_authorized": False,
                    "can_execute_claim_direction": False,
                    "can_prepare_evidence_appraisal_entry": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT in bindings:
            result_binding = bindings.get(ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW)
            decision_binding = bindings[ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT]
            if result_binding is None:
                raise ManagedExplicitClaimResultError(
                    "Explicit Claim result decision lacks its result"
                )
            result_bundle = self._explicit_claim_bundles.load_result(
                task_id=state.session.task_id,
                bundle_id=str(result_binding.child_result_id),
            )
            decision_bundle = self._explicit_claim_bundles.load_decision(
                result_bundle=result_bundle,
                decision_id=str(decision_binding.child_result_id),
            )
            decision = decision_bundle.decision
            if (
                decision_binding.child_result_type != "explicit_claim_result_researcher_decision"
                or decision_binding.child_artifact != decision_bundle.decision_artifact
            ):
                raise ManagedExplicitClaimResultError(
                    "Explicit Claim result decision binding drifted"
                )
            accepted = decision["action"] == "ACCEPT"
            permissions = self._closed_permissions()
            if accepted:
                permissions["control_prepare_claim_direction_entry"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status=(
                    "EXPLICIT_CLAIM_RESULT_ACCEPTED"
                    if accepted
                    else "EXPLICIT_CLAIM_RESULT_REJECTED"
                ),
                next_action=(
                    ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY.value if accepted else "NONE"
                ),
                action_owner=(ActionOwner.RUNTIME if accepted else ActionOwner.NONE),
                automatic_action_allowed=accepted,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The researcher selected the exact claims eligible only for "
                    "a future Claim Direction entry. Direction execution and "
                    "ClaimLedger remain closed."
                    if accepted
                    else "The researcher rejected this Explicit Claim result; no "
                    "downstream claim work is allowed."
                ),
                delegated_state={
                    "explicit_claim_result_bundle": result_bundle.bundle,
                    "explicit_claim_result_decision": decision,
                    "accepted_for_direction_preparation": decision[
                        "accepted_for_direction_preparation"
                    ],
                    "claims_formulated": True,
                    "can_prepare_claim_direction_entry": accepted,
                    "can_execute_claim_direction": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW in bindings:
            result_binding = bindings[ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW]
            if result_binding.child_result_type == ("explicit_claim_attempt_failure_terminal"):
                terminal = self._load_bound_explicit_claim_failure(
                    state=state,
                    binding=result_binding,
                )
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.EXECUTION,
                    status="EXPLICIT_CLAIM_ATTEMPT_HARD_BLOCKED",
                    next_action="NONE",
                    action_owner=ActionOwner.NONE,
                    automatic_action_allowed=False,
                    permissions=self._closed_permissions(),
                    blockers=(
                        {
                            "source": "ExplicitClaimFailureTerminal",
                            "code": terminal["failure_code"],
                            "downstream_effect": (
                                "Same-task retry and all downstream claim work are blocked."
                            ),
                        },
                    ),
                    instructions=(
                        "The Explicit Claim review failed closed. Start a new task "
                        "before any retry."
                    ),
                    delegated_state={
                        "requires_new_task": True,
                        "claims_formulated": False,
                        "can_prepare_claim_direction_entry": False,
                        "can_execute_claim_direction": False,
                        "can_enter_claim_ledger": False,
                    },
                )
            result_bundle = self._explicit_claim_bundles.load_result(
                task_id=state.session.task_id,
                bundle_id=str(result_binding.child_result_id),
            )
            if (
                result_binding.child_result_type != "managed_explicit_claim_result_bundle"
                or result_binding.child_artifact != result_bundle.artifact_index_artifact
            ):
                raise ManagedExplicitClaimResultError("Bound Explicit Claim result drifted")
            permissions = self._closed_permissions()
            permissions["control_decide_explicit_claim_result"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="EXPLICIT_CLAIM_RESULT_DECISION_REQUIRED",
                next_action=ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Review the exact final claim formulations, rewrites and blocks. "
                    "Accept an ordered nonempty subset or reject the result."
                ),
                delegated_state={
                    "explicit_claim_result_bundle": result_bundle.bundle,
                    "explicit_claim_result_bundle_artifact": (
                        result_bundle.artifact_index_artifact
                    ),
                    "required_confirmations": list(EXPLICIT_CLAIM_RESULT_CONFIRMATIONS),
                    "claims_formulated": True,
                    "can_prepare_claim_direction_entry": False,
                    "can_execute_claim_direction": False,
                    "can_enter_claim_ledger": False,
                    "truth_assessed": False,
                },
            )
        if ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL in bindings:
            proposal_binding = bindings[ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL]
            if proposal_binding.child_result_type == ("explicit_claim_attempt_failure_terminal"):
                terminal = self._load_bound_explicit_claim_failure(
                    state=state,
                    binding=proposal_binding,
                )
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.EXECUTION,
                    status="EXPLICIT_CLAIM_ATTEMPT_HARD_BLOCKED",
                    next_action="NONE",
                    action_owner=ActionOwner.NONE,
                    automatic_action_allowed=False,
                    permissions=self._closed_permissions(),
                    blockers=(
                        {
                            "source": "ExplicitClaimFailureTerminal",
                            "code": terminal["failure_code"],
                            "downstream_effect": (
                                "Same-task retry and all downstream claim work are blocked."
                            ),
                        },
                    ),
                    instructions=(
                        "The Explicit Claim Host attempt failed closed. Start a new "
                        "task before any retry."
                    ),
                    delegated_state={
                        "requires_new_task": True,
                        "claims_formulated": False,
                        "can_prepare_claim_direction_entry": False,
                        "can_execute_claim_direction": False,
                        "can_enter_claim_ledger": False,
                    },
                )
            proposal_bundle = self._explicit_claim_bundles.load_proposal(
                task_id=state.session.task_id,
                bundle_id=str(proposal_binding.child_result_id),
            )
            if (
                proposal_binding.child_artifact != proposal_bundle.artifact_index_artifact
                or proposal_binding.child_result_type != "managed_explicit_claim_proposal_bundle"
            ):
                raise ManagedExplicitClaimResultError("Bound Explicit Claim Proposal drifted")
            permissions = self._closed_permissions()
            permissions["control_execute_explicit_claim_formulation_review"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EXECUTION,
                status="READY_FOR_EXPLICIT_CLAIM_FORMULATION_REVIEW",
                next_action=(ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW.value),
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The Proposal and local deterministic check are bound. Prepare "
                    "one independent formulation review using the exact Proposal."
                ),
                delegated_state={
                    "explicit_claim_proposal_bundle": proposal_bundle.bundle,
                    "explicit_claim_proposal_bundle_artifact": (
                        proposal_bundle.artifact_index_artifact
                    ),
                    "model_access_authorized": True,
                    "proposal_release_leg_consumed": True,
                    "review_release_leg_consumed": False,
                    "claims_formulated": False,
                    "can_prepare_claim_direction_entry": False,
                    "can_execute_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS in bindings:
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="EXPLICIT_CLAIM_MODEL_ACCESS_CANCELLED",
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(),
                instructions=(
                    "The unconsumed Explicit Claim release was cancelled. "
                    "Neither model stage may execute for this task."
                ),
                delegated_state={
                    "model_access_authorized": False,
                    "release_cancelled": True,
                    "proposal_release_leg_consumed": False,
                    "review_release_leg_consumed": False,
                    "claims_formulated": False,
                    "can_prepare_claim_direction_entry": False,
                    "can_execute_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS in bindings:
            entry_binding = bindings.get(ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY)
            decision_binding = bindings[ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS]
            if entry_binding is None:
                raise ExplicitClaimAccessError("Explicit Claim access decision lacks its entry")
            entry_bundle = self._explicit_claim_entries.load(
                task_id=state.session.task_id,
                entry_id=str(entry_binding.child_result_id),
            )
            decision_bundle = self._explicit_claim_access.load_decision(entry_bundle=entry_bundle)
            decision = decision_bundle.decision
            if (
                decision_binding.child_result_type != "explicit_claim_model_access_decision"
                or decision_binding.child_result_id != decision["explicit_claim_access_decision_id"]
                or decision_binding.child_artifact != decision_bundle.decision_artifact
            ):
                raise ExplicitClaimAccessError("Explicit Claim access control binding drifted")
            if decision["action"] == "REJECT":
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.RESEARCHER_DECISION,
                    status="EXPLICIT_CLAIM_MODEL_ACCESS_REJECTED",
                    next_action="NONE",
                    action_owner=ActionOwner.NONE,
                    automatic_action_allowed=False,
                    permissions=self._closed_permissions(),
                    blockers=(),
                    instructions=(
                        "The researcher rejected this new claim-formulation use. "
                        "No abstract or proposal may be sent to a model."
                    ),
                    delegated_state={
                        "decision": decision,
                        "model_access_authorized": False,
                        "claims_formulated": False,
                        "can_prepare_claim_direction_entry": False,
                        "can_execute_claim_direction": False,
                        "can_enter_claim_ledger": False,
                    },
                )
            decision_intent = self._source_intent(state, decision_binding)
            release = build_explicit_claim_execution_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                source_control_revision=decision_intent.control_revision,
                source_control_event_sha256=control_event_sha256(decision_intent),
            )
            release_bundle = self._explicit_claim_access.load_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                release_id=str(release["explicit_claim_execution_release_id"]),
            )
            if release_bundle.release != release:
                raise ExplicitClaimAccessError(
                    "Explicit Claim execution release differs from authority"
                )
            permissions = self._closed_permissions()
            permissions["control_cancel_explicit_claim_model_access"] = True
            permissions["control_execute_explicit_claim_proposal"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="READY_FOR_EXPLICIT_CLAIM_PROPOSAL",
                next_action=(ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL.value),
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The researcher approved only the exact claim-formulation "
                    "packet. Prepare the Proposal leg; Claim Direction remains closed."
                ),
                delegated_state={
                    "entry": entry_bundle.entry,
                    "decision": decision,
                    "execution_release": release,
                    "model_access_authorized": True,
                    "proposal_release_leg_consumed": False,
                    "review_release_leg_consumed": False,
                    "claims_formulated": False,
                    "can_prepare_claim_direction_entry": False,
                    "can_execute_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY in bindings:
            entry_binding = bindings[ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY]
            entry_bundle = self._explicit_claim_entries.load(
                task_id=state.session.task_id,
                entry_id=str(entry_binding.child_result_id),
            )
            if (
                entry_binding.child_result_type != "managed_explicit_claim_entry"
                or entry_binding.child_result_id != entry_bundle.entry["explicit_claim_entry_id"]
                or entry_binding.child_artifact != entry_bundle.artifact_index_artifact
            ):
                raise ManagedExplicitClaimError(
                    "Managed Explicit Claim entry control binding drifted"
                )
            permissions = self._closed_permissions()
            permissions["control_decide_explicit_claim_model_access"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="EXPLICIT_CLAIM_MODEL_ACCESS_DECISION_REQUIRED",
                next_action=(ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS.value),
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Review the exact question, relevant abstract records, contract, "
                    "and two stage allowlists. Prior Relevance permission does not apply."
                ),
                delegated_state={
                    "entry": entry_bundle.entry,
                    "entry_artifact": entry_bundle.artifact_index_artifact,
                    "required_confirmations": list(EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS),
                    "required_model_plan_stages": [
                        "ExplicitClaimProposal",
                        "ExplicitClaimFormulationReview",
                    ],
                    "model_access_authorized": False,
                    "claims_formulated": False,
                    "can_prepare_claim_direction_entry": False,
                    "can_execute_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        failure_bindings = [
            binding
            for action in (
                ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
            )
            if (binding := bindings.get(action)) is not None
            and binding.child_result_type == "relevance_attempt_failure_terminal"
        ]
        if len(failure_bindings) > 1:
            raise RelevanceAttemptFailureTerminalError(
                "Relevance task has multiple hard-block terminals"
            )
        if failure_bindings:
            stored = self._load_bound_relevance_failure(
                state=state,
                binding=failure_bindings[0],
            )
            terminal = stored.terminal
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EXECUTION,
                status="RELEVANCE_ATTEMPT_HARD_BLOCKED",
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(
                    {
                        "source": "RelevanceAttemptFailureTerminal",
                        "code": terminal.failure_code,
                        "downstream_effect": (
                            "This task cannot retry or adopt a Host result; a new "
                            "task and new researcher approval are required."
                        ),
                    },
                ),
                instructions=(
                    "The prepared Relevance Host action could not be safely "
                    "attributed or adopted. Preserve this audit record and start "
                    "a new task before any retry."
                ),
                delegated_state={
                    "relevance_attempt_failure_terminal": terminal.to_dict(),
                    "relevance_attempt_failure_terminal_artifact": (stored.terminal_artifact),
                    "model_access_authorized": True,
                    "release_consumed": True,
                    "screening_executed": False,
                    "requires_new_task": True,
                    "can_enter_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.DECIDE_RELEVANCE_RESULT in bindings:
            result, receipt, receipt_artifact = self._load_bound_relevance_result(
                state=state,
                bindings=bindings,
            )
            decision_binding = bindings[ControlAction.DECIDE_RELEVANCE_RESULT]
            decision_bundle = self._relevance_result_decisions.load(
                result_bundle=result,
            )
            decision = decision_bundle.decision
            if (
                decision_binding.child_result_type != "relevance_result_researcher_decision"
                or decision_binding.child_result_id != decision.relevance_result_decision_id
                or decision_binding.child_artifact != decision_bundle.decision_artifact
                or decision.relevance_result_bundle_id
                != result.bundle["relevance_result_bundle_id"]
            ):
                raise RelevanceResultDecisionError(
                    "Bound Relevance result researcher decision drifted"
                )
            accepted = decision.action is RelevanceResultAction.ACCEPT
            permissions = self._closed_permissions()
            if accepted:
                permissions["control_prepare_explicit_claim_entry"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status=("RELEVANCE_RESULT_ACCEPTED" if accepted else "RELEVANCE_RESULT_REJECTED"),
                next_action=(
                    ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY.value if accepted else "NONE"
                ),
                action_owner=(ActionOwner.RUNTIME if accepted else ActionOwner.NONE),
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The researcher accepted this exact abstract-relevance result. "
                    "Prepare the local Explicit Claim entry; this does not authorize "
                    "model access, Claim Direction, or ClaimLedger."
                    if accepted
                    else "The researcher rejected this exact Relevance result; this "
                    "task cannot reuse or advance it."
                ),
                delegated_state={
                    "relevance_result_bundle": result.bundle,
                    "relevance_result_bundle_artifact": (result.artifact_index_artifact),
                    "relevance_result_decision": decision.to_dict(),
                    "relevance_result_decision_artifact": (decision_bundle.decision_artifact),
                    "review_model_action_receipt": receipt,
                    "review_model_action_receipt_artifact": receipt_artifact,
                    "result_accepted": accepted,
                    "screening_executed": True,
                    "explicit_claim_entry_prepared": False,
                    "can_enter_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW in bindings:
            result, receipt, receipt_artifact = self._load_bound_relevance_result(
                state=state,
                bindings=bindings,
            )
            permissions = self._closed_permissions()
            permissions["control_decide_relevance_result"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="RELEVANCE_RESULT_DECISION_REQUIRED",
                next_action=ControlAction.DECIDE_RELEVANCE_RESULT.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The blind review and terminal screening manifest are bound. "
                    "The researcher must accept or reject this exact result before "
                    "any downstream evidence work can be considered."
                ),
                delegated_state={
                    "relevance_result_bundle": result.bundle,
                    "relevance_result_bundle_artifact": (result.artifact_index_artifact),
                    "review_model_action_receipt": receipt,
                    "review_model_action_receipt_artifact": receipt_artifact,
                    "model_access_authorized": True,
                    "release_consumed": True,
                    "screening_executed": True,
                    "can_enter_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.EXECUTE_RELEVANCE_PROPOSAL in bindings:
            proposal_binding = bindings[ControlAction.EXECUTE_RELEVANCE_PROPOSAL]
            entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
            decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
            if entry_binding is None or decision_binding is None:
                raise RelevanceProposalBundleError(
                    "Bound Proposal lacks exact entry or access predecessors"
                )
            entry_bundle = self._relevance_entries.load(
                task_id=state.session.task_id,
                relevance_entry_id=str(entry_binding.child_result_id),
            )
            self._verify_current_relevance_runtime_identity(entry_bundle)
            decision_bundle = self._relevance_access.load_decision(
                entry_bundle=entry_bundle,
            )
            proposal_bundle = self._relevance_proposals.load(
                task_id=state.session.task_id,
                bundle_id=str(proposal_binding.child_result_id),
            )
            proposal_intent = self._source_intent(state, proposal_binding)
            request, request_artifact = self._load_relevance_host_request(
                state=state,
                intent=proposal_intent,
            )
            receipt_artifact = proposal_binding.model_action_receipt_artifact
            if receipt_artifact is None:
                raise RelevanceProposalBundleError("Bound Proposal omitted its Host receipt")
            receipt_payload = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=receipt_artifact,
            )
            receipt_id = str(receipt_payload.get("model_action_receipt_id", ""))
            receipt, authoritative_receipt_artifact = self._model_actions.load_receipt(
                task_id=state.session.task_id,
                model_action_receipt_id=receipt_id,
            )
            if (
                receipt != receipt_payload
                or authoritative_receipt_artifact != receipt_artifact
                or proposal_binding.child_result_type != "relevance_proposal_bundle"
                or proposal_binding.child_result_id
                != proposal_bundle.bundle.relevance_proposal_bundle_id
                or proposal_binding.child_artifact != proposal_bundle.artifact_index_artifact
                or proposal_bundle.bundle.relevance_entry_id
                != entry_bundle.entry.relevance_entry_id
                or proposal_bundle.bundle.relevance_access_decision_id
                != decision_bundle.decision.relevance_access_decision_id
                or proposal_bundle.bundle.model_action_request_id
                != request["model_action_request_id"]
                or proposal_bundle.bundle.model_action_request_artifact != request_artifact
            ):
                raise RelevanceProposalBundleError("Bound Proposal bundle or receipt drifted")
            expected_receipt = build_model_action_receipt(
                request=request,
                request_artifact=request_artifact,
                source_action_intent=proposal_intent,
                child_result_type="relevance_proposal_bundle",
                child_result_id=(proposal_bundle.bundle.relevance_proposal_bundle_id),
                child_artifact=proposal_bundle.artifact_index_artifact,
                stage_receipts=receipt["stage_receipts"],
            )
            if expected_receipt != receipt:
                raise RelevanceProposalBundleError("Bound Proposal Host receipt identity drifted")
            permissions = self._closed_permissions()
            permissions["control_execute_relevance_scientific_review"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EXECUTION,
                status="READY_FOR_RELEVANCE_SCIENTIFIC_REVIEW",
                next_action=(ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW.value),
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Proposal and its coordinator-owned deterministic check are "
                    "bound. Prepare only the separately approved blind review."
                ),
                delegated_state={
                    "relevance_proposal_bundle": (proposal_bundle.bundle.to_dict()),
                    "relevance_proposal_bundle_artifact": (proposal_bundle.artifact_index_artifact),
                    "proposal_model_action_receipt": receipt,
                    "proposal_model_action_receipt_artifact": receipt_artifact,
                    "model_access_authorized": True,
                    "release_consumed": True,
                    "screening_executed": False,
                    "can_enter_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS in bindings:
            entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
            decision_binding = bindings.get(ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS)
            cancellation_binding = bindings[ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS]
            if entry_binding is None or decision_binding is None:
                raise RelevanceAccessError("Relevance cancellation lacks exact predecessors")
            entry_bundle = self._relevance_entries.load(
                task_id=state.session.task_id,
                relevance_entry_id=str(entry_binding.child_result_id),
            )
            self._verify_current_relevance_runtime_identity(entry_bundle)
            decision_bundle = self._relevance_access.load_decision(
                entry_bundle=entry_bundle,
            )
            decision_intent = self._source_intent(state, decision_binding)
            release = build_relevance_execution_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                source_control_revision=decision_intent.control_revision,
                source_control_event_sha256=control_event_sha256(decision_intent),
            )
            release_bundle = self._relevance_access.load_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                release_id=release.relevance_execution_release_id,
            )
            cancellation_bundle = self._relevance_access.load_cancellation(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                release_bundle=release_bundle,
            )
            if (
                cancellation_binding.child_result_type != "relevance_model_access_cancellation"
                or cancellation_binding.child_result_id
                != cancellation_bundle.cancellation.relevance_access_cancellation_id
                or cancellation_binding.child_artifact != cancellation_bundle.cancellation_artifact
            ):
                raise RelevanceAccessError("Relevance cancellation control binding drifted")
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="RELEVANCE_MODEL_ACCESS_CANCELLED",
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(),
                instructions=(
                    "The researcher permanently cancelled the unconsumed release. "
                    "No Proposal or model request may run for this task."
                ),
                delegated_state={
                    "cancellation": cancellation_bundle.cancellation.to_dict(),
                    "model_access_authorized": False,
                    "release_cancelled": True,
                    "release_consumed": False,
                    "screening_executed": False,
                    "can_enter_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS in bindings:
            entry_binding = bindings.get(ControlAction.PREPARE_RELEVANCE_ENTRY)
            decision_binding = bindings[ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS]
            if entry_binding is None:
                raise RelevanceAccessError("Relevance access decision lacks a bound entry")
            entry_bundle = self._relevance_entries.load(
                task_id=state.session.task_id,
                relevance_entry_id=str(entry_binding.child_result_id),
            )
            self._verify_current_relevance_runtime_identity(entry_bundle)
            decision_bundle = self._relevance_access.load_decision(
                entry_bundle=entry_bundle,
            )
            if (
                decision_binding.child_result_type != "relevance_model_access_decision"
                or decision_binding.child_result_id
                != decision_bundle.decision.relevance_access_decision_id
                or decision_binding.child_artifact != decision_bundle.decision_artifact
            ):
                raise RelevanceAccessError("Relevance access control binding drifted")
            decision = decision_bundle.decision
            if decision.action is RelevanceModelAccessAction.REJECT:
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.RESEARCHER_DECISION,
                    status="RELEVANCE_MODEL_ACCESS_REJECTED",
                    next_action="NONE",
                    action_owner=ActionOwner.NONE,
                    automatic_action_allowed=False,
                    permissions=self._closed_permissions(),
                    blockers=(),
                    instructions=(
                        "The researcher rejected disclosure of this abstract batch. "
                        "No model request or screening may run."
                    ),
                    delegated_state={
                        "decision": decision.to_dict(),
                        "model_access_authorized": False,
                        "screening_executed": False,
                        "can_enter_claim_direction": False,
                        "can_enter_claim_ledger": False,
                    },
                )
            decision_intent = self._source_intent(state, decision_binding)
            release = build_relevance_execution_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                source_control_revision=decision_intent.control_revision,
                source_control_event_sha256=control_event_sha256(decision_intent),
            )
            release_bundle = self._relevance_access.load_release(
                entry_bundle=entry_bundle,
                decision_bundle=decision_bundle,
                release_id=release.relevance_execution_release_id,
            )
            if release_bundle.release != release:
                raise RelevanceAccessError(
                    "Relevance execution release differs from current authority"
                )
            permissions = self._closed_permissions()
            permissions["control_cancel_relevance_model_access"] = True
            permissions["control_execute_relevance_proposal"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="READY_FOR_RELEVANCE_PROPOSAL",
                next_action=ControlAction.EXECUTE_RELEVANCE_PROPOSAL.value,
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "The exact abstract batch is authorized only for the approved "
                    "Proposal and separate review executors. No model call has run. "
                    "The unconsumed release may still be cancelled."
                ),
                delegated_state={
                    "decision": decision.to_dict(),
                    "execution_release": release.to_dict(),
                    "execution_release_artifact": release_bundle.release_artifact,
                    "model_access_authorized": True,
                    "release_consumed": False,
                    "cancellation_confirmation": (RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION),
                    "screening_executed": False,
                    "can_enter_claim_direction": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.PREPARE_RELEVANCE_ENTRY in bindings:
            entry_binding = bindings[ControlAction.PREPARE_RELEVANCE_ENTRY]
            bundle = self._relevance_entries.load(
                task_id=state.session.task_id,
                relevance_entry_id=str(entry_binding.child_result_id),
            )
            self._verify_current_relevance_runtime_identity(bundle)
            if (
                entry_binding.child_result_type != "relevance_screening_entry"
                or entry_binding.child_artifact != bundle.artifact_index_artifact
            ):
                raise RelevanceScreeningEntryStoreError("Relevance entry control binding drifted")
            permissions = self._closed_permissions()
            permissions["control_decide_relevance_model_access"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="RELEVANCE_MODEL_ACCESS_DECISION_REQUIRED",
                next_action=ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Inspect this exact bounded abstract snapshot before deciding whether "
                    "one model may read it. No model access or screening has occurred."
                ),
                delegated_state={
                    "relevance_entry_id": bundle.entry.relevance_entry_id,
                    "relevance_workflow_id": bundle.entry.relevance_workflow_id,
                    "record_count": bundle.entry.record_count,
                    "present_abstract_count": bundle.entry.present_abstract_count,
                    "missing_abstract_count": bundle.entry.missing_abstract_count,
                    "instruction_like_record_count": (bundle.entry.instruction_like_record_count),
                    "model_access_authorized": False,
                    "screening_executed": False,
                    "can_enter_claim_direction": False,
                    "can_enter_claim_ledger": False,
                    "decision_confirmations": list(RELEVANCE_MODEL_ACCESS_CONFIRMATIONS),
                    "entry_artifact": bundle.entry_artifact,
                    "artifact_index_artifact": bundle.artifact_index_artifact,
                },
            )
        if ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION in bindings:
            terminal_binding = bindings[ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION]
            terminal_payload = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=terminal_binding.child_artifact or {},
            )
            attempt = self._evidence_network_attempts.load(
                task_id=state.session.task_id,
                attempt_id=str(terminal_payload["attempt_id"]),
            )
            if (
                attempt.terminal is None
                or attempt.terminal_artifact != terminal_binding.child_artifact
                or attempt.terminal.terminal_id != terminal_binding.child_result_id
            ):
                raise EvidenceNetworkAttemptError(
                    "Terminal control binding differs from its authoritative attempt"
                )
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EXECUTION,
                status="EVIDENCE_SEARCH_CITATION_TERMINAL",
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(),
                instructions=(
                    "Search and Citation identity execution is terminal. M4g does not "
                    "authorize relevance screening or scientific conclusions."
                ),
                delegated_state={
                    "terminal": attempt.terminal.to_dict(),
                    "terminal_artifact": attempt.terminal_artifact,
                    "can_proceed_to_relevance_screening": False,
                    "can_enter_claim_ledger": False,
                },
            )
        if ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS in bindings:
            decision_binding = bindings[ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS]
            entry_binding = bindings.get(ControlAction.AUTHOR_EVIDENCE_ENTRY)
            if entry_binding is None:
                raise EvidenceEntryBundleStoreError("Network decision lacks a bound Evidence entry")
            entry = self._load_evidence_entry(state, entry_binding)
            decision = self._evidence_network_decisions.load(
                task_id=state.session.task_id,
                evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
            )
            if (
                decision_binding.child_result_id != decision.decision.decision_id
                or decision_binding.child_artifact != decision.decision_artifact
            ):
                raise EvidenceNetworkDecisionError("Network decision control binding drifted")
            if decision.decision.action.value == "REJECT":
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.RESEARCHER_DECISION,
                    status="EVIDENCE_NETWORK_REJECTED",
                    next_action="NONE",
                    action_owner=ActionOwner.NONE,
                    automatic_action_allowed=False,
                    permissions=self._closed_permissions(),
                    blockers=(),
                    instructions="The researcher rejected this exact network request.",
                    delegated_state={
                        "decision": decision.decision.to_dict(),
                        "network_execution_authorized": False,
                    },
                )
            release = self._build_current_evidence_network_release(
                state=state,
                entry=entry,
                decision_bundle=decision,
                decision_binding=decision_binding,
            )
            permissions = self._closed_permissions()
            if release.release_status == "READY_FOR_NETWORK_EXECUTION":
                permissions["control_execute_evidence_search_citation"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status=(
                    "READY_FOR_EVIDENCE_NETWORK_EXECUTION"
                    if release.release_status == "READY_FOR_NETWORK_EXECUTION"
                    else "EVIDENCE_NETWORK_RELEASE_BLOCKED"
                ),
                next_action=(
                    ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION.value
                    if release.release_status == "READY_FOR_NETWORK_EXECUTION"
                    else "NONE"
                ),
                action_owner=(
                    ActionOwner.RUNTIME
                    if release.release_status == "READY_FOR_NETWORK_EXECUTION"
                    else ActionOwner.NONE
                ),
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=tuple(
                    {
                        "source": "EvidenceNetworkExecutionRelease",
                        "code": code,
                        "downstream_effect": "No PubMed request may start.",
                    }
                    for code in release.blocker_codes
                ),
                instructions=(
                    "Execute only this exact release through the task-facing M4g action; "
                    "direct Evidence tools remain blocked."
                ),
                delegated_state={
                    "decision": decision.decision.to_dict(),
                    "execution_release": release.to_dict(),
                    "network_execution_authorized": (
                        release.release_status == "READY_FOR_NETWORK_EXECUTION"
                    ),
                },
            )
        if ControlAction.AUTHOR_EVIDENCE_ENTRY in bindings:
            evidence_entry = self._load_evidence_entry(
                state,
                bindings[ControlAction.AUTHOR_EVIDENCE_ENTRY],
            )
            if (state.session.coordinator_contract_version
                    == M5_EVIDENCE_COMPLETION_CONTRACT_VERSION):
                proposal = ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL
                if proposal not in bindings and state.pending_action_intent is None:
                    permissions = self._closed_permissions()
                    permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[proposal]] = True
                    return self._snapshot(
                        state, phase=CoordinatorPhase.TASK_COMPLETION,
                        status="EVIDENCE_DELIVERY_SCOPE_AUTHORING_REQUIRED",
                        next_action=proposal.value, action_owner=ActionOwner.MODEL,
                        automatic_action_allowed=False, permissions=permissions, blockers=(),
                        instructions="Prepare an exact full-scope Evidence proposal; no execution is authorized.",
                        delegated_state={"evidence_entry_bundle_id": evidence_entry.evidence_entry_bundle_id,
                                         "network_execution_authorized": False},
                    )
                delegated = self._completion.discover(task_id=state.session.task_id)
                return self._project_m5_completion_state(state, delegated)
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EVIDENCE_ENTRY,
                status="EVIDENCE_ENTRY_RESEARCHER_DECISION_REQUIRED",
                next_action=ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions={
                    **self._closed_permissions(),
                    "control_decide_evidence_network_access": True,
                },
                blockers=(),
                instructions=(
                    "The reviewed Evidence entry is frozen and no network request has run. "
                    "Inspect the exact query, omissions, endpoint scope and limitations, "
                    "then record one APPROVE or REJECT decision. No network request has run."
                ),
                delegated_state={
                    "evidence_entry_bundle_id": (evidence_entry.evidence_entry_bundle_id),
                    "candidate_id": evidence_entry.candidate.candidate_id,
                    "scientific_review_id": (evidence_entry.scientific_review.review_id),
                    "network_execution_authorized": False,
                    "full_scope_claim": False,
                    "decision_confirmations": list(EVIDENCE_NETWORK_CONFIRMATIONS),
                },
            )
        if ControlAction.COMPILE_FOCUSED_PLAN in bindings:
            if focused_review is None:
                raise FocusedPlanCompilationStoreError(
                    "Focused compilation has no verified review predecessor"
                )
            self._load_focused_compilation(
                state,
                bindings[ControlAction.COMPILE_FOCUSED_PLAN],
                focused_review=focused_review,
            )
            if state.session.coordinator_contract_version not in M5_COORDINATOR_CONTRACT_VERSIONS:
                return self._blocked(
                    state,
                    source="CoordinatorContractVersion",
                    code="M5_SUCCESSOR_SESSION_REQUIRED",
                    effect=(
                        "Historical sessions remain readable but cannot project or mutate "
                        "the M5 task-completion frontier."
                    ),
                    detail=None,
                    phase=CoordinatorPhase.TASK_COMPLETION,
                )
            delegated = self._completion.discover(task_id=state.session.task_id)
            if delegated.get("status") == "COVERAGE_EPOCH_REQUIRED":
                return self._project_m4b_execution(state, delegated)
            if delegated.get("status") in {
                "COVERAGE_EPOCH_REVIEW_REQUIRED",
                "COVERAGE_ADJUDICATION_REQUIRED",
            }:
                guarded = self._project_existing_epoch_guard(state, delegated)
                if guarded is not None:
                    return guarded
            return self._project_m5_completion_state(state, delegated)

        if focused_review is not None:
            permissions = self._closed_permissions()
            permissions["control_compile_focused_plan"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.RESEARCHER_DECISION,
                status="FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED",
                next_action=ControlAction.COMPILE_FOCUSED_PLAN.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "An independent researcher must inspect the exact focused omissions and "
                    "submit the existing focused-plan decision contract."
                ),
            )

        if decomposition is not None:
            readiness = dict(self._focus_readiness(decomposition))
            constraints = tuple(str(item) for item in readiness.get("execution_constraints", ()))
            route_a = None
            if state.session.coordinator_contract_version in M5_ROUTE_A_CONTRACT_VERSIONS:
                route_a = self._route_a_assessment(decomposition)
            if constraints and route_a and route_a.independent_lane_ids:
                attributed = {c for gap in route_a.analysis_gaps for c in gap.constraints}
                if set(constraints) <= attributed:
                    permissions = self._closed_permissions()
                    permissions["control_prepare_evidence_entry"] = True
                    return self._snapshot(
                        state,
                        phase=CoordinatorPhase.EVIDENCE_ENTRY,
                        status="READY_FOR_EVIDENCE_ENTRY_AUTHORING",
                        next_action=ControlAction.AUTHOR_EVIDENCE_ENTRY.value,
                        action_owner=ActionOwner.MODEL,
                        automatic_action_allowed=False,
                        permissions=permissions,
                        blockers=(),
                        instructions=(
                            "Author only an independent Evidence lane. Analysis remains UNCOVERED "
                            "and blocked by DatasetPassport; no network or analysis is authorized."
                        ),
                        next_action_context={
                            "eligible_lane_count": len(route_a.independent_lane_ids),
                            "network_execution_authorized": False,
                            "route_a_assessment": route_a.to_dict(),
                        },
                    )
            if constraints:
                code = (
                    "DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED"
                    if requires_dataset_passport_verification(constraints)
                    else "FOCUS_EXECUTION_CONSTRAINTS_UNRESOLVED"
                )
                return self._blocked(
                    state,
                    source="FocusedPlanExecutionConstraints",
                    code=code,
                    effect="No focused Provider call or downstream analysis is allowed.",
                    detail=execution_constraint_block_message(constraints),
                    phase=CoordinatorPhase.FOCUS_SELECTION,
                )
            if not readiness.get("runtime_eligible"):
                if readiness.get("evidence_runtime_eligible"):
                    permissions = self._closed_permissions()
                    permissions["control_prepare_evidence_entry"] = True
                    return self._snapshot(
                        state,
                        phase=CoordinatorPhase.EVIDENCE_ENTRY,
                        status="READY_FOR_EVIDENCE_ENTRY_AUTHORING",
                        next_action=ControlAction.AUTHOR_EVIDENCE_ENTRY.value,
                        action_owner=ActionOwner.MODEL,
                        automatic_action_allowed=False,
                        permissions=permissions,
                        blockers=(),
                        instructions=(
                            "Prepare one bounded Host Evidence entry from the exact "
                            "eligible Search-to-Citation lanes; no network work is authorized."
                        ),
                        next_action_context={
                            "eligible_lane_count": int(
                                readiness.get("evidence_runtime_eligible_count", 0)
                            ),
                            "network_execution_authorized": False,
                        },
                    )
                return self._blocked(
                    state,
                    source="AnalysisWorkflowRegistry",
                    code="NO_RUNTIME_ELIGIBLE_CAPABILITY",
                    effect="No focused candidate or executable Plan can be created.",
                    detail="No exact applicable analysis Runtime Capability is registered.",
                    phase=CoordinatorPhase.FOCUS_SELECTION,
                )
            permissions = self._closed_permissions()
            permissions["control_advance_focus_select"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.FOCUS_SELECTION,
                status="READY_FOR_FOCUS_SELECTION",
                next_action=ControlAction.FOCUS_SELECT.value,
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=True,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Run one bounded focused selection and independent review against the exact "
                    "verified decomposition bundle."
                ),
            )

        dispatch_request = self._dispatch_request(state)
        classification_binding = bindings.get(ControlAction.CLASSIFY_REQUEST)
        if classification_binding is not None:
            if classification_binding.child_result_type == "semantic_dispatch_failure_terminal":
                failure = self._load_semantic_dispatch_failure(
                    state,
                    classification_binding,
                )
                return self._blocked(
                    state,
                    source="SemanticDispatchClassificationAttempt",
                    code=str(failure.terminal["failure_code"]),
                    effect=(
                        "The single classification attempt is closed; no decomposition "
                        "or repeated submission is allowed for this task."
                    ),
                    detail=str(failure.terminal["failure_reason"]),
                    phase=CoordinatorPhase.SESSION_DISPATCH,
                )
            classification = self._load_semantic_dispatch_binding(
                state,
                classification_binding,
            )
            dispatch = self._dispatcher.dispatch_bound_assessment(
                dispatch_request,
                classification.assessment,
                minimum_automatic_decomposition_confidence=(
                    SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
                ),
            )
            if classification.classification["dispatch_decision"] != dispatch.to_dict():
                raise SemanticDispatchBindingError(
                    "Bound semantic classification no longer produces its stored route"
                )
        else:
            dispatch = self._dispatcher.dispatch(dispatch_request)
        if dispatch.status is DispatchStatus.BLOCKED_AFTER_BINDING:
            return self._blocked(
                state,
                source="BoundSemanticDispatch",
                code=str(
                    dispatch.reasons[0] if dispatch.reasons else "BOUND_CLASSIFICATION_BLOCKED"
                ),
                effect="No scientific decomposition or route substitution is allowed.",
                detail=None,
                phase=CoordinatorPhase.SESSION_DISPATCH,
            )
        if dispatch.status is DispatchStatus.NEEDS_CLARIFICATION:
            return self._snapshot(
                state,
                phase=CoordinatorPhase.SESSION_DISPATCH,
                status=dispatch.status.value,
                next_action=str(dispatch.next_stage or "WAIT_FOR_USER_CONFIRMATION"),
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(
                    {
                        "source": "Dispatcher",
                        "code": str(dispatch.reasons[0] if dispatch.reasons else "CLARIFICATION"),
                        "downstream_effect": "Scientific decomposition is not allowed yet.",
                    },
                ),
                instructions=str(dispatch.clarification_question or "Clarification is required."),
            )
        if dispatch.status is DispatchStatus.OUT_OF_SCOPE:
            return self._snapshot(
                state,
                phase=CoordinatorPhase.SESSION_DISPATCH,
                status=dispatch.status.value,
                next_action=str(dispatch.next_stage or "NONE"),
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(
                    {
                        "source": "Dispatcher",
                        "code": str(dispatch.reasons[0] if dispatch.reasons else "OUT_OF_SCOPE"),
                        "downstream_effect": "This request cannot enter the research pipeline.",
                    },
                ),
                instructions="The request is outside the research Agent's supported scope.",
            )
        if (
            dispatch.status is DispatchStatus.NEEDS_MODEL_CLASSIFICATION
            and classification_binding is None
            and state.session.coordinator_contract_version in M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS
        ):
            permissions = self._closed_permissions()
            permissions["control_classify_request"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.SESSION_DISPATCH,
                status="READY_FOR_SEMANTIC_CLASSIFICATION",
                next_action=ControlAction.CLASSIFY_REQUEST.value,
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Prepare one bounded semantic classification request. The action "
                    "does not answer the scientific question or authorize tools/network."
                ),
                next_action_context={
                    "classification_contract_sha256": (semantic_classification_contract_sha256()),
                    "dispatcher_identity_sha256": (
                        semantic_dispatcher_identity()["identity_sha256"]
                    ),
                    "minimum_automatic_decomposition_confidence": (
                        SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
                    ),
                    "live_model_access_authorized": False,
                },
            )
        if not dispatch.requires_scientific_decomposition:
            return self._snapshot(
                state,
                phase=CoordinatorPhase.SESSION_DISPATCH,
                status=dispatch.status.value,
                next_action=str(dispatch.next_stage or "MODEL_CLASSIFICATION_REQUIRED"),
                action_owner=ActionOwner.MODEL,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=(
                    {
                        "source": "Dispatcher",
                        "code": "SCIENTIFIC_DECOMPOSITION_NOT_AUTHORIZED",
                        "downstream_effect": "The M4a research route cannot start.",
                    },
                ),
                instructions="Resolve dispatch before scientific decomposition.",
            )
        permissions = self._closed_permissions()
        permissions["control_advance_decompose"] = True
        return self._snapshot(
            state,
            phase=CoordinatorPhase.DECOMPOSITION,
            status="READY_FOR_DECOMPOSITION",
            next_action=ControlAction.DECOMPOSE.value,
            action_owner=ActionOwner.MODEL,
            automatic_action_allowed=True,
            permissions=permissions,
            blockers=(),
            instructions=(
                "Run one bounded Intent, QuestionGraph and independent scientific review chain."
            ),
        )

    def _load_decomposition(
        self,
        state: ControlState,
        binding: ControlEvent,
    ) -> Any:
        self._verify_binding_artifact(state, binding)
        if binding.child_result_type != "task_decomposition_bundle":
            raise TaskDecompositionBundleStoreError(
                "DECOMPOSE binding has the wrong child result type"
            )
        bundle = self._decompositions.load(
            task_id=state.session.task_id,
            decomposition_bundle_id=str(binding.child_result_id),
        )
        if (
            not isinstance(bundle.intent, Mapping)
            or bundle.intent.get("raw_text") != state.session.normalized_request
        ):
            raise TaskDecompositionBundleStoreError(
                "DECOMPOSE bundle does not bind the immutable session request"
            )
        if bundle.artifact_index_artifact != binding.child_artifact:
            raise TaskDecompositionBundleStoreError(
                "DECOMPOSE binding differs from the authoritative Artifact Index"
            )
        return bundle

    def _load_evidence_entry(
        self,
        state: ControlState,
        binding: ControlEvent,
    ) -> Any:
        self._verify_binding_artifact(state, binding)
        if binding.child_result_type != "evidence_entry_bundle":
            raise EvidenceEntryBundleStoreError(
                "AUTHOR_EVIDENCE_ENTRY binding has the wrong child result type"
            )
        bundle = self._evidence_entries.load(
            task_id=state.session.task_id,
            evidence_entry_bundle_id=str(binding.child_result_id),
        )
        if (
            bundle.evidence_entry_bundle_id != binding.child_result_id
            or bundle.artifact_index_artifact != binding.child_artifact
        ):
            raise EvidenceEntryBundleStoreError(
                "Evidence-entry binding differs from its authoritative Artifact Index"
            )
        source_intents = tuple(
            event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_INTENT
            and event.event_id == binding.source_action_intent_event_id
            and event.schema_version == "5.0.0"
            and event.action_type is ControlAction.AUTHOR_EVIDENCE_ENTRY
        )
        if len(source_intents) != 1:
            raise EvidenceEntryBundleStoreError(
                "Evidence-entry binding lacks one exact v5 source intent"
            )
        request, request_artifact = self._load_host_request(
            state=state,
            intent=source_intents[0],
        )
        self._verify_current_host_request_context(
            state=state,
            action=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            request=request,
        )
        source_binding = build_host_model_action_source_binding(
            request=request,
            request_artifact=request_artifact,
            source_action_intent=source_intents[0],
        )
        self._verify_current_evidence_entry_bundle(
            state=state,
            bundle=bundle,
            expected_source_binding=source_binding,
        )
        return bundle

    def _verify_current_evidence_entry_bundle(
        self,
        *,
        state: ControlState,
        bundle: Any,
        expected_source_binding: Mapping[str, Any],
    ) -> None:
        context = self._action_context(
            state,
            action=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            decision_payload=None,
        )
        decomposition = context["decomposition"]
        current_lanes = tuple(context["evidence_entry_eligible_lanes"])
        candidate = bundle.candidate
        matching_lanes = tuple(
            lane
            for lane in current_lanes
            if lane.node_id == candidate.selected_question_node["node_id"]
            and lane.node_sha256 == candidate.selected_question_node_sha256
        )
        if (
            bundle.host_model_action_source_binding != dict(expected_source_binding)
            or candidate.source_decomposition_bundle_id != decomposition.decomposition_bundle_id
            or candidate.source_decomposition_bundle_artifact
            != decomposition.artifact_index_artifact
            or candidate.capability_retrieval_sha256
            != _payload_sha256(context["capability_retrieval"].to_dict())
            or candidate.capability_registry_sha256 != self._capability_registry.registry_sha256
            or candidate.selection_policy_registry_sha256
            != self._capability_registry.selection_policy_registry_sha256
            or candidate.playbook_registry_sha256
            != self._capability_registry.playbook_registry_sha256
            or candidate.evidence_runtime_registry_sha256
            != self._evidence_runtime_registry.registry_sha256
            or len(matching_lanes) != 1
        ):
            raise EvidenceEntryBundleStoreError(
                "Evidence-entry bundle differs from its current authoritative sources"
            )

    def _project_m4b_execution(
        self,
        state: ControlState,
        delegated: Mapping[str, Any],
        *,
        allow_existing_coverage_epoch: bool = False,
    ) -> dict[str, Any]:
        try:
            execution = self._execution_releases.resolve(
                state=state,
                allow_existing_coverage_epoch=allow_existing_coverage_epoch,
            )
        except CoordinatorExecutionError as error:
            return self._blocked(
                state,
                source="WorkNodeExecutionReleaseBuilder",
                code=error.code,
                effect="No WorkNode action is allowed until the exact approved Plan head is trusted.",
                detail=str(error),
                phase=CoordinatorPhase.EXECUTION,
            )
        runtime_nodes = execution.current_history.state.nodes
        active = [
            node
            for node in runtime_nodes
            if node.status
            in {
                WorkNodeRuntimeStatus.RUNNING,
                WorkNodeRuntimeStatus.REVIEW_REQUIRED,
                WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            }
        ]
        if len(active) > 1:
            return self._blocked(
                state,
                source="PlanExecutionStore",
                code="MULTIPLE_ACTIVE_WORK_NODES",
                effect="The sequential coordinator cannot choose among concurrent active WorkNodes.",
                detail=None,
                phase=CoordinatorPhase.EXECUTION,
            )
        retry_selected = None
        retry_authorization: dict[str, Any] | None = None
        retry_settled_blocker: dict[str, Any] | None = None
        if active:
            node = active[0]
            if node.status is WorkNodeRuntimeStatus.FAILED_RETRYABLE:
                prior = self._latest_m4b_outcome_for_attempt(
                    state,
                    plan_id=execution.current_plan.plan_id,
                    work_node_id=node.work_node_id,
                    attempt_number=node.attempt_count,
                )
                if prior is None:
                    return self._blocked(
                        state,
                        source="ResearchTaskActionOutcomeStore",
                        code="FAILED_ATTEMPT_OUTCOME_MISSING",
                        effect="The failed attempt cannot be retried without its exact coordinator outcome.",
                        detail=None,
                        phase=CoordinatorPhase.EXECUTION,
                    )
                outcome, outcome_artifact, _ = prior
                outcome_class = str(outcome.get("outcome_class", ""))
                if outcome_class == "RETRY_AUTHORIZED":
                    retry_artifact = outcome.get("retry_decision_artifact")
                    retry_id = outcome.get("retry_decision_id")
                    source_event_id = outcome.get("source_work_node_event_id")
                    source_event_sha = outcome.get("source_work_node_event_sha256")
                    if (
                        not isinstance(retry_artifact, Mapping)
                        or not isinstance(retry_id, str)
                        or not isinstance(source_event_id, str)
                        or not isinstance(source_event_sha, str)
                    ):
                        return self._blocked(
                            state,
                            source="ResearchTaskActionOutcomeStore",
                            code="RETRY_AUTHORIZATION_UNTRUSTED",
                            effect="The retry authorization is incomplete.",
                            detail=None,
                            phase=CoordinatorPhase.EXECUTION,
                        )
                    retry_selected = node
                    retry_authorization = {
                        "prior_outcome_id": outcome["action_outcome_id"],
                        "prior_outcome_artifact": outcome_artifact,
                        "retry_decision_id": retry_id,
                        "retry_decision_artifact": dict(retry_artifact),
                        "failed_work_node_event_id": source_event_id,
                        "failed_work_node_event_sha256": source_event_sha,
                    }
                    active = []
                elif outcome_class == "RETRY_ABANDONED_FOR_REPLAN":
                    retry_settled_blocker = {
                        "source": "WorkNodeRetryDecision",
                        "code": "WORK_NODE_RETRY_ABANDONED_FOR_REPLAN",
                        "work_node_id": node.work_node_id,
                        "downstream_effect": (
                            "Preserve the failed node as a coverage blocker and replan recommendation."
                        ),
                    }
                    active = []
                elif (
                    outcome_class == "INTERRUPTED_ATTEMPT_ABANDONED"
                    and outcome.get("execution_release_id") is None
                ):
                    retry_settled_blocker = {
                        "source": "ResearchTaskActionOutcome",
                        "code": "UNRELEASED_ATTEMPT_REQUIRES_REPLAN",
                        "work_node_id": node.work_node_id,
                        "downstream_effect": (
                            "The external interrupted attempt has no release provenance and cannot be retried by M4b."
                        ),
                    }
                    active = []
                elif outcome_class not in {
                    "EXECUTION_FAILED_RETRYABLE",
                    "INTERRUPTED_ATTEMPT_ABANDONED",
                }:
                    return self._blocked(
                        state,
                        source="ResearchTaskActionOutcomeStore",
                        code="FAILED_ATTEMPT_OUTCOME_INVALID",
                        effect="The failed attempt outcome does not authorize a retry decision.",
                        detail=None,
                        phase=CoordinatorPhase.EXECUTION,
                    )
            if active:
                node = active[0]
                action, permission, status, owner = {
                    WorkNodeRuntimeStatus.RUNNING: (
                        ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
                        "control_recover_interrupted_work_node_attempt",
                        "WORK_NODE_INTERRUPTED_RECOVERY_REQUIRED",
                        ActionOwner.RESEARCHER,
                    ),
                    WorkNodeRuntimeStatus.REVIEW_REQUIRED: (
                        ControlAction.FINALIZE_WORK_NODE_REVIEW,
                        "control_finalize_work_node_review",
                        "WORK_NODE_SCIENTIFIC_REVIEW_REQUIRED",
                        ActionOwner.MODEL,
                    ),
                    WorkNodeRuntimeStatus.FAILED_RETRYABLE: (
                        ControlAction.DECIDE_WORK_NODE_RETRY,
                        "control_decide_work_node_retry",
                        "WORK_NODE_RETRY_DECISION_REQUIRED",
                        ActionOwner.RESEARCHER,
                    ),
                }[node.status]
                permissions = self._closed_permissions()
                permissions[permission] = True
                next_context = {
                    "plan_id": execution.current_plan.plan_id,
                    "work_node_id": node.work_node_id,
                    "attempt_number": node.attempt_count,
                    "last_event_id": node.last_event_id,
                }
                if node.status is WorkNodeRuntimeStatus.REVIEW_REQUIRED:
                    latest = self._latest_m4b_outcome_for_attempt(
                        state,
                        plan_id=execution.current_plan.plan_id,
                        work_node_id=node.work_node_id,
                        attempt_number=node.attempt_count,
                    )
                    if latest is not None and latest[0].get("outcome_class") == "REVIEW_BLOCKED":
                        return self._blocked(
                            state,
                            source="ResearchTaskActionOutcome",
                            code=str(latest[0].get("error_code") or "WORK_NODE_REVIEW_BLOCKED"),
                            effect="The existing review bundle cannot be overwritten or silently adopted.",
                            detail=None,
                            phase=CoordinatorPhase.EXECUTION,
                        )
                    try:
                        next_context = self._review_node_context(
                            state,
                            plan_id=execution.current_plan.plan_id,
                            work_node_id=node.work_node_id,
                            attempt_number=node.attempt_count,
                        )
                    except ResearchTaskCoordinatorActionError as error:
                        return self._blocked(
                            state,
                            source="ResearchTaskActionOutcomeStore",
                            code="REVIEW_SOURCE_OUTCOME_MISSING",
                            effect="The WorkNode stage cannot enter coordinator scientific review.",
                            detail=str(error),
                            phase=CoordinatorPhase.EXECUTION,
                        )
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.EXECUTION,
                    status=status,
                    next_action=action.value,
                    action_owner=owner,
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=(),
                    instructions="Advance only this exact WorkNode action; no automatic retry or loop is allowed.",
                    delegated_state=delegated,
                    next_action_context=next_context,
                )

        ready_by_id = {
            node.work_node_id: node
            for node in runtime_nodes
            if node.status is WorkNodeRuntimeStatus.READY
        }
        selected = retry_selected or next(
            (
                ready_by_id[node.work_node_id]
                for node in execution.current_plan.nodes
                if node.work_node_id in ready_by_id
            ),
            None,
        )
        if selected is not None:
            try:
                release = self._execution_releases.build(
                    state=state,
                    work_node_id=selected.work_node_id,
                    retry_authorization=retry_authorization,
                )
                release_artifact = self._execution_release_store.persist(release)
            except CoordinatorExecutionError as error:
                return self._blocked(
                    state,
                    source="WorkNodeExecutionReleaseBuilder",
                    code=error.code,
                    effect="The selected READY WorkNode cannot receive an exact execution release.",
                    detail=str(error),
                    phase=CoordinatorPhase.EXECUTION,
                )
            if release["status"] == "TYPED_ARTIFACT_BINDING_REQUIRED":
                try:
                    candidate = self._execution_releases.build_input_binding_candidate(
                        state=state,
                        work_node_id=selected.work_node_id,
                        retry_authorization=retry_authorization,
                    )
                except CoordinatorExecutionError as error:
                    return self._blocked(
                        state,
                        source="WorkNodeInputBinding",
                        code=error.code,
                        effect="The dependent WorkNode cannot form a typed binding candidate.",
                        detail=str(error),
                        phase=CoordinatorPhase.EXECUTION,
                    )
                permissions = self._closed_permissions()
                permissions["control_bind_dependent_work_node_inputs"] = True
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.EXECUTION,
                    status="WORK_NODE_INPUT_BINDING_REQUIRED",
                    next_action=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS.value,
                    action_owner=ActionOwner.RUNTIME,
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=tuple(
                        {
                            "source": "WorkNodeExecutionRelease",
                            "code": str(code),
                            "work_node_id": selected.work_node_id,
                            "downstream_effect": (
                                "Persist one exact typed binding, then stop and re-inspect."
                            ),
                        }
                        for code in release["blocker_codes"]
                    ),
                    instructions=(
                        "Bind the exact completed producer Artifacts to this dependent "
                        "WorkNode; do not invoke the consumer."
                    ),
                    delegated_state=delegated,
                    next_action_context={
                        "plan_id": release["plan_id"],
                        "work_node_id": release["work_node_id"],
                        "binding_candidate_id": candidate["work_node_input_binding_id"],
                        "io_contract_id": candidate["io_contract_id"],
                        "io_contract_sha256": candidate["io_contract_sha256"],
                        "execution_release_id": release["execution_release_id"],
                        "execution_release_artifact": release_artifact,
                    },
                )
            if release["status"] == "DEPENDENCY_INPUTS_BOUND":
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.EXECUTION,
                    status="DEPENDENCY_INPUTS_BOUND",
                    next_action="NONE",
                    action_owner=ActionOwner.NONE,
                    automatic_action_allowed=False,
                    permissions=self._closed_permissions(),
                    blockers=(
                        {
                            "source": "WorkNodeExecutionRelease",
                            "code": "DEPENDENT_WORK_NODE_EXECUTION_NOT_IMPLEMENTED",
                            "work_node_id": selected.work_node_id,
                            "downstream_effect": (
                                "M4c ends at a non-executable preview; M4d must define "
                                "attempt context and terminal semantics."
                            ),
                        },
                    ),
                    instructions=(
                        "Do not execute this dependent WorkNode. Plan and pre-review M4d first."
                    ),
                    delegated_state=delegated,
                    next_action_context={
                        "execution_release_id": release["execution_release_id"],
                        "execution_release_artifact": release_artifact,
                        "work_node_input_binding_id": release["work_node_input_binding_id"],
                        "work_node_input_binding_artifact": release[
                            "work_node_input_binding_artifact"
                        ],
                    },
                )
            if release["status"] not in {
                "READY_FOR_ROOT_EXECUTION",
                "READY_FOR_DEPENDENT_EXECUTION",
            }:
                blocker_codes = list(release["blocker_codes"])
                if release.get("work_node_input_binding_id") is not None:
                    return self._snapshot(
                        state,
                        phase=CoordinatorPhase.EXECUTION,
                        status="BLOCKED",
                        next_action="NONE",
                        action_owner=ActionOwner.NONE,
                        automatic_action_allowed=False,
                        permissions=self._closed_permissions(),
                        blockers=tuple(
                            {
                                "source": "WorkNodeExecutionRelease",
                                "code": str(code),
                                "work_node_id": selected.work_node_id,
                                "downstream_effect": (
                                    "The current typed binding cannot cross the input "
                                    "or data-admission boundary."
                                ),
                            }
                            for code in blocker_codes
                        ),
                        instructions=(
                            "Keep the current binding as immutable evidence; do not "
                            "rebind or execute until its blockers change."
                        ),
                        delegated_state=delegated,
                        next_action_context={
                            "execution_release_id": release["execution_release_id"],
                            "execution_release_artifact": release_artifact,
                            "work_node_input_binding_id": release["work_node_input_binding_id"],
                            "work_node_input_binding_artifact": release[
                                "work_node_input_binding_artifact"
                            ],
                        },
                    )
                return self._blocked(
                    state,
                    source="WorkNodeExecutionRelease",
                    code=(
                        str(blocker_codes[0])
                        if blocker_codes
                        else "WORK_NODE_EXECUTION_RELEASE_BLOCKED"
                    ),
                    effect="The READY WorkNode cannot cross the current input or data-admission boundary.",
                    detail=None,
                    phase=CoordinatorPhase.EXECUTION,
                )
            permissions = self._closed_permissions()
            permissions["control_execute_next_work_node"] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.EXECUTION,
                status="WORK_NODE_EXECUTION_READY",
                next_action=ControlAction.EXECUTE_NEXT_WORK_NODE.value,
                action_owner=ActionOwner.RUNTIME,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=(),
                instructions=(
                    "Execute exactly one released WorkNode using its frozen root or "
                    "dependent protocol, then stop and re-inspect."
                ),
                delegated_state=delegated,
                next_action_context={
                    "execution_release_id": release["execution_release_id"],
                    "execution_release_artifact": release_artifact,
                    "plan_id": release["plan_id"],
                    "work_node_id": release["work_node_id"],
                    "attempt_number": release["attempt_number_to_claim"],
                },
            )

        settled_blockers = tuple(
            {
                "source": "PlanExecutionStore",
                "code": f"WORK_NODE_{node.status.value}",
                "work_node_id": node.work_node_id,
                "downstream_effect": (
                    "Preserve this node as a coverage blocker and non-binding replan recommendation."
                ),
            }
            for node in runtime_nodes
            if node.status
            in {
                WorkNodeRuntimeStatus.REVISION_REQUIRED,
                WorkNodeRuntimeStatus.BLOCKED,
                WorkNodeRuntimeStatus.BLOCKED_BY_DEPENDENCY,
            }
        ) + ((retry_settled_blocker,) if retry_settled_blocker else ())
        return self._project_m5_completion_state(
            state,
            delegated,
            blockers=settled_blockers,
        )

    def _m5_resolution_decisions(
        self,
        state: ControlState,
    ) -> tuple[tuple[ControlEvent, dict[str, Any]], ...]:
        intents = {
            event.event_id: event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_INTENT
        }
        decisions: list[tuple[ControlEvent, dict[str, Any]]] = []
        for event in state.events:
            if event.event_kind is not ControlEventKind.ACTION_BINDING:
                continue
            intent = intents.get(str(event.source_action_intent_event_id))
            if (
                intent is None
                or intent.action_type is not ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION
                or event.child_result_type != "execution_resolution_decision"
                or event.child_artifact is None
                or event.child_result_id is None
            ):
                continue
            bundle = self._m5_decisions.load_execution_resolution(
                task_id=state.session.task_id,
                decision_id=str(event.child_result_id),
            )
            if bundle.artifact != event.child_artifact:
                raise ResearchTaskControlStoreError(
                    "Execution-resolution binding differs from its immutable Store"
                )
            decisions.append((event, bundle.decision))
        return tuple(decisions)

    def _m5_active_round_start_revision(self, state: ControlState) -> int:
        return max(
            (
                event.control_revision
                for event, decision in self._m5_resolution_decisions(state)
                if decision["action"] == "CREATE_SUCCESSOR_DELIVERY_SCOPE"
            ),
            default=0,
        )

    def _m5_active_replan_context(
        self,
        state: ControlState,
    ) -> dict[str, Any] | None:
        start_revision = self._m5_active_round_start_revision(state)
        if start_revision == 0:
            return None
        matches = [
            (event, decision)
            for event, decision in self._m5_resolution_decisions(state)
            if event.control_revision == start_revision
            and decision["action"] == "CREATE_SUCCESSOR_DELIVERY_SCOPE"
        ]
        if len(matches) != 1 or matches[0][0].child_artifact is None:
            raise ResearchTaskControlStoreError(
                "Active successor round lacks one exact replan decision"
            )
        event, decision = matches[0]
        return {
            **decision,
            "decision_artifact": dict(event.child_artifact),
        }

    def _m5_active_bindings(
        self,
        state: ControlState,
    ) -> dict[ControlAction, ControlEvent]:
        return self._bindings_by_action(
            state,
            after_revision=self._m5_active_round_start_revision(state),
        )

    def _m5_report_round_start_revision(self, state: ControlState) -> int:
        intents = {
            event.event_id: event
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_INTENT
        }
        blocked_revisions: list[int] = []
        for event in state.events:
            if (
                event.event_kind is not ControlEventKind.ACTION_BINDING
                or event.child_artifact is None
            ):
                continue
            intent = intents.get(str(event.source_action_intent_event_id))
            if intent is None or intent.action_type is not ControlAction.DECIDE_REPORT_RESULT:
                continue
            manifest = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=event.child_artifact,
            )
            if manifest.get("status") == "BLOCKED":
                blocked_revisions.append(event.control_revision)
        return max(blocked_revisions, default=self._m5_active_round_start_revision(state))

    def _m5_active_report_bindings(
        self,
        state: ControlState,
    ) -> dict[ControlAction, ControlEvent]:
        return self._bindings_by_action(
            state,
            after_revision=self._m5_report_round_start_revision(state),
        )

    def _project_m5_completion_state(
        self,
        state: ControlState,
        delegated: Mapping[str, Any],
        *,
        blockers: tuple[Mapping[str, Any], ...] = (),
    ) -> dict[str, Any]:
        if state.session.coordinator_contract_version not in M5_COORDINATOR_CONTRACT_VERSIONS:
            raise ResearchTaskCoordinatorActionError(
                "Historical coordinator sessions cannot project M5 completion actions"
            )
        pending = state.pending_action_intent
        if (
            pending is not None
            and pending.action_type in M5_F2_ACTIONS | M5_F3_ACTIONS | M5_F4_ACTIONS | M5_F5_ACTIONS
        ):
            action = pending.action_type
            permissions = self._closed_permissions()
            if action in M5_F2_MODEL_ACTIONS | M5_F4_MODEL_ACTIONS:
                permissions[
                    {
                        ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: (
                            "control_adopt_evidence_delivery_scope_proposal"
                        ),
                        ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: (
                            "control_adopt_focused_delivery_scope_proposal"
                        ),
                        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: (
                            "control_adopt_delivery_scope_review"
                        ),
                        ControlAction.SUBMIT_REPORT_PROPOSAL: ("control_adopt_report_proposal"),
                        ControlAction.FINALIZE_REPORT_REVIEW: ("control_adopt_report_review"),
                    }[action]
                ] = True
                permissions[M5_TASK_COMPLETION_CANCELLATION_PERMISSION] = True
                status = "MODEL_ACTION_RESULT_REQUIRED"
                owner = ActionOwner.MODEL
                instructions = (
                    "The exact M5 model request is pending. Adopt one valid structured "
                    "result or record an explicit researcher-owned cancellation; do not "
                    "prepare a changed request at this revision."
                )
            else:
                permissions["control_resume_interrupted_action"] = True
                status = "INTERRUPTED_ACTION_RECOVERY_REQUIRED"
                owner = (
                    ActionOwner.RESEARCHER
                    if action
                    in {
                        ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
                        ControlAction.SELECT_COVERAGE_EPOCH,
                        ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
                        ControlAction.DECIDE_REPORT_RESULT,
                        ControlAction.SELECT_APPROVED_REPORT,
                        ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
                    }
                    else ActionOwner.RUNTIME
                )
                instructions = (
                    "The exact M5 action intent is durable. Resume only that same action "
                    "so the existing immutable child can be recovered and bound."
                )
            return self._snapshot(
                state,
                phase=CoordinatorPhase.TASK_COMPLETION,
                status=status,
                next_action=action.value,
                action_owner=owner,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=blockers,
                instructions=instructions,
                delegated_state={
                    **dict(delegated),
                    "pending_action_key_sha256": pending.action_key_sha256,
                    "pending_model_action_request_artifact": (
                        pending.model_action_request_artifact
                    ),
                },
            )
        bindings = self._m5_active_bindings(state)
        f5_projection = self._project_m5_f5_frontier(
            state,
            delegated,
            blockers=blockers,
        )
        if f5_projection is not None:
            return f5_projection
        resolution_decisions = self._m5_resolution_decisions(state)
        if resolution_decisions and delegated.get("next_action") != "NONE":
            decision_binding, resolution = resolution_decisions[-1]
            if resolution["action"] == "CANCEL_TASK":
                permissions = self._closed_permissions()
                next_action = ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION
                permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[next_action]] = True
                return self._snapshot(
                    state,
                    phase=CoordinatorPhase.TASK_COMPLETION,
                    status="TASK_CANCELLATION_TERMINAL_PREPARATION_REQUIRED",
                    next_action=next_action.value,
                    action_owner=ActionOwner.RUNTIME,
                    automatic_action_allowed=False,
                    permissions=permissions,
                    blockers=blockers,
                    instructions=(
                        "Prepare only the source-bound cancellation terminal; do not "
                        "resume coverage or report writing."
                    ),
                    delegated_state={
                        **dict(delegated),
                        "execution_resolution_decision_id": resolution["decision_id"],
                        "execution_resolution_decision_artifact": (decision_binding.child_artifact),
                    },
                )
            if (
                resolution["action"] == "CONTINUE_EXISTING_EXECUTION"
                and delegated.get("status") == "REPLAN_REQUIRED"
            ):
                return self._project_m4b_execution(
                    state,
                    delegated,
                    allow_existing_coverage_epoch=True,
                )
        completed_f2 = 0
        f2_sequence = m5_f2_sequence(state.session.coordinator_contract_version)
        for action in f2_sequence:
            if action not in bindings:
                break
            completed_f2 += 1
        if completed_f2 < len(f2_sequence):
            action = f2_sequence[completed_f2]
            permission = M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]
            permissions = self._closed_permissions()
            permissions[permission] = True
            owner = (
                ActionOwner.MODEL
                if action in M5_F2_MODEL_ACTIONS
                else (
                    ActionOwner.RESEARCHER
                    if action is ControlAction.DECIDE_DELIVERY_SCOPE_RESULT
                    else ActionOwner.RUNTIME
                )
            )
            return self._snapshot(
                state,
                phase=CoordinatorPhase.TASK_COMPLETION,
                status=(
                    "FOCUSED_DELIVERY_SCOPE_AUTHORING_REQUIRED"
                    if completed_f2 == 0
                    else "DELIVERY_SCOPE_F2_ACTION_REQUIRED"
                ),
                next_action=action.value,
                action_owner=owner,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=blockers,
                instructions=(
                    "Advance exactly one source-bound E2n action, then stop and re-inspect."
                ),
                delegated_state={
                    **dict(delegated),
                    "m5_f2_completed_actions": [
                        item.value for item in f2_sequence[:completed_f2]
                    ],
                },
            )
        selection_binding = bindings.get(ControlAction.SELECT_COVERAGE_EPOCH)
        adjudication_binding = bindings.get(ControlAction.ADJUDICATE_EXECUTION_COVERAGE)
        if (state.session.coordinator_contract_version == M5_EVIDENCE_COMPLETION_CONTRACT_VERSION
                and adjudication_binding is not None
                and ControlAction.DECIDE_RESEARCH_TASK_TERMINAL not in bindings
                and isinstance(delegated.get("coverage_matrix"), Mapping)
                and delegated["coverage_matrix"].get("status") == "BLOCKED"
                and delegated.get("report") is None):
            action = ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION
            permissions = self._closed_permissions()
            permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]] = True
            return self._snapshot(
                state, phase=CoordinatorPhase.TASK_COMPLETION,
                status="EVIDENCE_BLOCKED_TERMINAL_PREPARATION_REQUIRED",
                next_action=action.value, action_owner=ActionOwner.RUNTIME,
                automatic_action_allowed=False, permissions=permissions, blockers=blockers,
                instructions="Prepare the exact blocked/no-report packet; no execution failure is asserted.",
                delegated_state=dict(delegated),
            )
        if selection_binding is not None and (
            adjudication_binding is None
            or adjudication_binding.control_revision < selection_binding.control_revision
        ):
            selection = self._m5_decisions.load_coverage_epoch_selection(
                task_id=state.session.task_id,
                selection_id=str(selection_binding.child_result_id),
            )
            if selection.artifact != selection_binding.child_artifact:
                raise ResearchTaskControlStoreError(
                    "Coverage selection binding differs from its immutable Store"
                )
            current_ids = sorted(
                bundle.coverage_epoch_id
                for bundle in self._coverage_epochs.current_for_contract(
                    task_id=state.session.task_id,
                    delivery_scope_contract_id=str(
                        selection.selection["delivery_scope_contract_id"]
                    ),
                )
            )
            if current_ids != selection.selection["candidate_coverage_epoch_ids"]:
                return self._blocked(
                    state,
                    source="TaskCompletionDecisionStore",
                    code="COVERAGE_EPOCH_SELECTION_STALE",
                    effect=(
                        "The selected epoch cannot be adjudicated against a changed candidate inventory."
                    ),
                    detail=None,
                    phase=CoordinatorPhase.TASK_COMPLETION,
                )
            permissions = self._closed_permissions()
            action = ControlAction.ADJUDICATE_EXECUTION_COVERAGE
            permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.TASK_COMPLETION,
                status="COVERAGE_ADJUDICATION_REQUIRED",
                next_action=action.value,
                action_owner=ActionOwner.RUNTIME,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=blockers,
                instructions=("Adjudicate only the exact researcher-selected current epoch."),
                delegated_state={
                    **dict(delegated),
                    "selected_coverage_epoch_id": selection.selection["selected_coverage_epoch_id"],
                    "coverage_epoch_selection_id": selection.selection_id,
                    "coverage_epoch_selection_artifact": selection.artifact,
                },
            )
        f4_projection = self._project_m5_f4_frontier(
            state,
            delegated,
            blockers=blockers,
        )
        if f4_projection is not None:
            return f4_projection
        if delegated.get("next_action") == "NONE":
            return self._snapshot(
                state,
                phase=CoordinatorPhase.TASK_COMPLETION,
                status=str(delegated["status"]),
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=blockers,
                instructions=str(delegated["instructions"]),
                delegated_state=dict(delegated),
            )
        try:
            frontier = project_task_completion_frontier(delegated)
        except TaskCompletionFrontierError as error:
            return self._blocked(
                state,
                source="M5TaskCompletionFrontier",
                code="M5_TASK_COMPLETION_FRONTIER_UNMAPPED",
                effect="No task-completion mutation is allowed until this frontier is specified.",
                detail=str(error),
                phase=CoordinatorPhase.TASK_COMPLETION,
            )
        permissions = self._closed_permissions()
        permissions[frontier.permission] = True
        delegated_state = dict(delegated)
        delegated_state["m5_frontier"] = frontier.to_dict()
        return self._snapshot(
            state,
            phase=CoordinatorPhase.TASK_COMPLETION,
            status=frontier.status,
            next_action=frontier.action.value,
            action_owner=frontier.owner,
            automatic_action_allowed=False,
            permissions=permissions,
            blockers=blockers,
            instructions=str(delegated["instructions"]),
            delegated_state=delegated_state,
        )

    def _project_m5_f4_frontier(
        self,
        state: ControlState,
        delegated: Mapping[str, Any],
        *,
        blockers: tuple[Mapping[str, Any], ...],
    ) -> dict[str, Any] | None:
        next_action = str(delegated.get("next_action", ""))
        report_bindings = self._m5_active_report_bindings(state)
        selection_binding = report_bindings.get(ControlAction.SELECT_APPROVED_REPORT)
        if selection_binding is not None:
            selection = self._m5_decisions.load_approved_report_selection(
                task_id=state.session.task_id,
                selection_id=str(selection_binding.child_result_id),
            )
            if selection.artifact != selection_binding.child_artifact:
                raise ResearchTaskControlStoreError(
                    "Approved-report selection binding differs from its immutable Store"
                )
            current = tuple(
                manifest
                for manifest in self._report_workflow_store.current_terminals_for_matrix(
                    task_id=state.session.task_id,
                    coverage_matrix_id=str(selection.selection["coverage_matrix_id"]),
                )
                if manifest["status"] == "FULL_RESEARCH_TASK_REPORT_APPROVED"
            )
            current_candidates = sorted(
                (
                    {
                        "report_workflow_id": str(item["workflow_id"]),
                        "report_result_id": str(item["result_id"]),
                        "report_manifest_artifact": self._report_manifest_artifact(item),
                    }
                    for item in current
                ),
                key=lambda item: (item["report_result_id"], item["report_workflow_id"]),
            )
            if current_candidates != selection.selection["candidate_reports"]:
                return self._blocked(
                    state,
                    source="TaskCompletionDecisionStore",
                    code="APPROVED_REPORT_SELECTION_STALE",
                    effect=(
                        "The selected report cannot enter E2q after the approved-report "
                        "candidate inventory changed."
                    ),
                    detail=None,
                    phase=CoordinatorPhase.TASK_COMPLETION,
                )
            return self._m5_f5_normal_preparation_projection(
                state,
                delegated={
                    **dict(delegated),
                    "approved_report_selection_id": selection.selection_id,
                    "approved_report_selection_artifact": selection.artifact,
                    "selected_report_workflow_id": selection.selection[
                        "selected_report_workflow_id"
                    ],
                    "selected_report_result_id": selection.selection["selected_report_result_id"],
                    "selected_report_manifest_artifact": selection.selection[
                        "selected_report_manifest_artifact"
                    ],
                },
                blockers=blockers,
            )

        if next_action == "CAPTURE_REPORT_WRITING_INPUTS":
            completed = 0
            for action in M5_F4_SEQUENCE:
                if action not in report_bindings:
                    break
                completed += 1
            if completed >= len(M5_F4_SEQUENCE):
                raise ResearchTaskControlStoreError(
                    "Completed report control round lacks an approved or blocked terminal"
                )
            action = M5_F4_SEQUENCE[completed]
            permissions = self._closed_permissions()
            permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]] = True
            owner = (
                ActionOwner.MODEL
                if action in M5_F4_MODEL_ACTIONS
                else (
                    ActionOwner.RESEARCHER
                    if action is ControlAction.DECIDE_REPORT_RESULT
                    else ActionOwner.RUNTIME
                )
            )
            return self._snapshot(
                state,
                phase=CoordinatorPhase.TASK_COMPLETION,
                status=(
                    "REPORT_WRITING_INPUTS_REQUIRED"
                    if completed == 0
                    else "REPORT_F4_ACTION_REQUIRED"
                ),
                next_action=action.value,
                action_owner=owner,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=blockers,
                instructions=(
                    "Advance exactly one source-bound E2p action, then stop and re-inspect."
                ),
                delegated_state={
                    **dict(delegated),
                    "m5_f4_completed_actions": [item.value for item in M5_F4_SEQUENCE[:completed]],
                },
            )
        if next_action == "SELECT_APPROVED_REPORT":
            action = ControlAction.SELECT_APPROVED_REPORT
            permissions = self._closed_permissions()
            permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]] = True
            return self._snapshot(
                state,
                phase=CoordinatorPhase.TASK_COMPLETION,
                status="APPROVED_REPORT_SELECTION_REQUIRED",
                next_action=action.value,
                action_owner=ActionOwner.RESEARCHER,
                automatic_action_allowed=False,
                permissions=permissions,
                blockers=blockers,
                instructions=(
                    "Select one exact current approved report; do not infer a preferred report."
                ),
                delegated_state=dict(delegated),
            )
        if next_action == "PREPARE_RESEARCH_TASK_TERMINAL_DECISION":
            coverage = delegated.get("coverage_matrix")
            if isinstance(coverage, Mapping) and coverage.get("status") == "BLOCKED":
                return None
            return self._m5_f5_normal_preparation_projection(
                state,
                delegated=dict(delegated),
                blockers=blockers,
            )
        return None

    def _m5_f5_normal_preparation_projection(
        self,
        state: ControlState,
        *,
        delegated: Mapping[str, Any],
        blockers: tuple[Mapping[str, Any], ...],
    ) -> dict[str, Any]:
        action = ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION
        permissions = self._closed_permissions()
        permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]] = True
        return self._snapshot(
            state,
            phase=CoordinatorPhase.TASK_COMPLETION,
            status="RESEARCH_TASK_TERMINAL_PREPARATION_REQUIRED",
            next_action=action.value,
            action_owner=ActionOwner.RUNTIME,
            automatic_action_allowed=False,
            permissions=permissions,
            blockers=blockers,
            instructions=(
                "Prepare the exact approved-report E2q source packet; only the researcher "
                "may choose the later terminal action."
            ),
            delegated_state=dict(delegated),
        )

    def _project_m5_f5_frontier(
        self,
        state: ControlState,
        delegated: Mapping[str, Any],
        *,
        blockers: tuple[Mapping[str, Any], ...],
    ) -> dict[str, Any] | None:
        bindings = self._m5_active_bindings(state)
        decision_binding = bindings.get(ControlAction.DECIDE_RESEARCH_TASK_TERMINAL)
        if decision_binding is not None:
            if decision_binding.child_result_type == "research_task_terminal_manifest":
                return None
            if (
                decision_binding.child_result_type != "research_task_terminal_nonterminal_decision"
                or decision_binding.child_artifact is None
            ):
                raise ResearchTaskControlStoreError(
                    "Bound E2q decision has an unsupported child type"
                )
            decision = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=decision_binding.child_artifact,
            )
            if decision.get("action") != "CONTINUE_OR_REPLAN":
                raise ResearchTaskControlStoreError(
                    "Nonterminal E2q binding does not contain CONTINUE_OR_REPLAN"
                )
            return self._snapshot(
                state,
                phase=CoordinatorPhase.TASK_COMPLETION,
                status="E2Q_CONTINUE_OR_REPLAN_RECORDED",
                next_action="NONE",
                action_owner=ActionOwner.NONE,
                automatic_action_allowed=False,
                permissions=self._closed_permissions(),
                blockers=blockers,
                instructions=(
                    "This exact E2q source round is closed without a terminal. A changed "
                    "execution or contract source snapshot is required before another E2q action."
                ),
                delegated_state={
                    **dict(delegated),
                    "researcher_terminal_action": "CONTINUE_OR_REPLAN",
                    "terminal_created": False,
                    "source_round_closed": True,
                },
            )
        preparations = [
            binding
            for action in {
                ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
                ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
            }
            if (binding := bindings.get(action)) is not None
        ]
        if not preparations:
            return None
        if len(preparations) != 1 or preparations[0].child_artifact is None:
            raise ResearchTaskControlStoreError(
                "E2q preparation bindings are ambiguous or incomplete"
            )
        preparation = preparations[0]
        packet = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=preparation.child_artifact,
        )
        if packet.get("workflow_id") != preparation.child_result_id:
            raise ResearchTaskControlStoreError(
                "Prepared E2q packet differs from its control binding"
            )
        action = ControlAction.DECIDE_RESEARCH_TASK_TERMINAL
        permissions = self._closed_permissions()
        permissions[M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action]] = True
        return self._snapshot(
            state,
            phase=CoordinatorPhase.TASK_COMPLETION,
            status="RESEARCH_TASK_TERMINAL_DECISION_REQUIRED",
            next_action=action.value,
            action_owner=ActionOwner.RESEARCHER,
            automatic_action_allowed=False,
            permissions=permissions,
            blockers=blockers,
            instructions=(
                "Review the exact E2q completion packet and choose one eligible researcher action."
            ),
            delegated_state={
                **dict(delegated),
                "terminal_workflow_id": packet["workflow_id"],
                "completion_packet_id": packet["completion_packet_id"],
                "terminal_eligible_actions": [
                    action_name
                    for action_name, field_name in {
                        "APPROVE_COMPLETE": "approve_complete",
                        "ACCEPT_PARTIAL_AND_CLOSE": "accept_partial_and_close",
                        "CONFIRM_FAILED": "confirm_failed",
                        "CANCEL_TASK": "cancel_task",
                        "CONTINUE_OR_REPLAN": "continue_or_replan",
                    }.items()
                    if packet["terminal_eligibility"][field_name]
                    and not (
                        state.session.coordinator_contract_version
                        == M5_EVIDENCE_COMPLETION_CONTRACT_VERSION
                        and all(row["event_count"] == 0 for row in packet["plan_event_bindings"])
                        and action_name not in {"CANCEL_TASK", "CONTINUE_OR_REPLAN"}
                    )
                ],
            },
        )

    def _project_existing_epoch_guard(
        self,
        state: ControlState,
        delegated: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        try:
            execution = self._execution_releases.resolve(
                state=state,
                allow_existing_coverage_epoch=True,
            )
        except CoordinatorExecutionError as error:
            return self._blocked(
                state,
                source="WorkNodeExecutionReleaseBuilder",
                code=error.code,
                effect="The existing E2o epoch cannot be compared with a trusted Plan frontier.",
                detail=str(error),
                phase=CoordinatorPhase.EXECUTION,
            )
        actionable = [
            node
            for node in execution.current_history.state.nodes
            if node.status
            in {
                WorkNodeRuntimeStatus.READY,
                WorkNodeRuntimeStatus.RUNNING,
                WorkNodeRuntimeStatus.REVIEW_REQUIRED,
                WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            }
        ]
        if actionable:
            return self._blocked(
                state,
                source="ResearchTaskCompletionStateResolver",
                code="COVERAGE_CAPTURED_BEFORE_EXECUTION_FRONTIER_SETTLED",
                effect="Do not execute more Plan work against an already frozen E2o epoch.",
                detail=None,
                phase=CoordinatorPhase.EXECUTION,
            )
        return None

    def _load_focused_review(
        self,
        state: ControlState,
        binding: ControlEvent,
    ) -> Any:
        index = self._verify_binding_artifact(state, binding)
        if binding.child_result_type != "focused_plan_review_bundle":
            raise FocusedPlanCompilationStoreError(
                "FOCUS_SELECT binding has the wrong child result type"
            )
        candidate_id = _required_string(index, "focused_plan_candidate_id")
        review_id = _required_string(index, "focused_plan_review_receipt_id")
        if binding.child_result_id != review_id:
            raise FocusedPlanCompilationStoreError(
                "FOCUS_SELECT result ID differs from its Artifact Index"
            )
        bundle = self._focused_entries.load_review(
            task_id=state.session.task_id,
            focused_plan_candidate_id=candidate_id,
            focused_plan_review_receipt_id=review_id,
        )
        if bundle.artifact_index_artifact != binding.child_artifact:
            raise FocusedPlanCompilationStoreError(
                "FOCUS_SELECT binding differs from the authoritative Artifact Index"
            )
        return bundle

    def _load_focused_compilation(
        self,
        state: ControlState,
        binding: ControlEvent,
        *,
        focused_review: Any,
    ) -> Any:
        index = self._verify_binding_artifact(state, binding)
        if binding.child_result_type != "focused_plan_compilation_bundle":
            raise FocusedPlanCompilationStoreError(
                "COMPILE_FOCUSED_PLAN binding has the wrong child result type"
            )
        compilation_id = _required_string(index, "focused_plan_compilation_id")
        if binding.child_result_id != compilation_id:
            raise FocusedPlanCompilationStoreError(
                "Focused compilation result ID differs from its Artifact Index"
            )
        bundle = self._focused_compilations.load(
            task_id=state.session.task_id,
            focused_plan_compilation_id=compilation_id,
        )
        bundle = self._focused_compilations.verify_current(bundle)
        if bundle.artifact_index_artifact != binding.child_artifact:
            raise FocusedPlanCompilationStoreError(
                "Focused compilation binding differs from its authoritative Artifact Index"
            )
        if (
            bundle.result.candidate.focused_plan_candidate_id
            != focused_review.focused_plan_candidate_id
            or bundle.result.review_receipt.focused_plan_review_receipt_id
            != focused_review.focused_plan_review_receipt_id
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused compilation does not descend from the bound focused review"
            )
        return bundle

    def _verify_binding_artifact(
        self,
        state: ControlState,
        binding: ControlEvent,
    ) -> dict[str, Any]:
        artifact = binding.child_artifact
        if artifact is None:
            raise _ChildArtifactVerificationError(
                "Control binding omitted its child Artifact reference"
            )
        try:
            payload = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=artifact,
            )
        except ResearchTaskControlStoreError as error:
            raise _ChildArtifactVerificationError(str(error)) from error
        return payload

    def _default_focus_readiness(
        self,
        bundle: TaskDecompositionBundle,
    ) -> Mapping[str, Any]:
        source_graph = research_question_graph_from_payload(bundle.question_graph)
        source_review = scientific_review_from_payload(bundle.scientific_review)
        retrieval = CapabilityRetriever(self._capability_registry).retrieve(
            source_graph,
            source_review,
        )
        runtime_eligible = focused_plan_runtime_eligible_selections(
            retrieval,
            self._workflow_registry,
            research_intent=source_graph.intent,
            capability_registry=self._capability_registry,
        )
        constraints = focused_plan_runtime_blocking_execution_constraints(
            retrieval,
            source_graph.intent,
            self._workflow_registry,
            capability_registry=self._capability_registry,
        )
        evidence_lanes = evidence_entry_runtime_eligible_lanes(
            source_graph,
            source_review,
            retrieval,
            capability_registry=self._capability_registry,
            runtime_registry=self._evidence_runtime_registry,
        )
        return {
            "runtime_eligible": bool(runtime_eligible),
            "execution_constraints": list(constraints),
            "evidence_runtime_eligible": bool(evidence_lanes),
            "evidence_runtime_eligible_count": len(evidence_lanes),
        }

    @staticmethod
    def _bindings_by_action(
        state: ControlState,
        *,
        after_revision: int = 0,
    ) -> dict[ControlAction, ControlEvent]:
        intents: dict[str, ControlAction] = {}
        bindings: dict[ControlAction, ControlEvent] = {}
        for event in state.events:
            if event.event_kind is ControlEventKind.ACTION_INTENT:
                if event.action_type is None:
                    raise ResearchTaskControlStoreError("Control action intent is missing its type")
                intents[event.event_id] = event.action_type
            elif event.event_kind is ControlEventKind.ACTION_BINDING:
                if event.control_revision <= after_revision:
                    continue
                source_id = str(event.source_action_intent_event_id)
                try:
                    action = intents[source_id]
                except KeyError as error:
                    raise ResearchTaskControlStoreError(
                        "Control binding references an unknown action intent"
                    ) from error
                if action in {
                    ControlAction.CLASSIFY_REQUEST,
                    ControlAction.DECOMPOSE,
                    ControlAction.AUTHOR_EVIDENCE_ENTRY,
                    ControlAction.FOCUS_SELECT,
                    ControlAction.COMPILE_FOCUSED_PLAN,
                    ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
                    ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
                    ControlAction.PREPARE_RELEVANCE_ENTRY,
                    ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS,
                    ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
                    ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
                    ControlAction.DECIDE_RELEVANCE_RESULT,
                    ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
                    ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS,
                    ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
                    ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT,
                    ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY,
                    ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS,
                    ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS,
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
                    ControlAction.DECIDE_CLAIM_DIRECTION_RESULT,
                } or (
                    action in M5_F2_ACTIONS | M5_F3_ACTIONS | M5_F4_ACTIONS | M5_F5_ACTIONS
                    and event.child_result_type != "task_completion_model_action_cancellation"
                ):
                    bindings[action] = event
        return bindings

    def _verify_m4b_outcome_history(self, state: ControlState) -> None:
        """Deep-replay every ordered M4b outcome and its authoritative sources."""

        intents: dict[str, ControlEvent] = {}
        plan_events: dict[str, tuple[WorkNodeEvent, ...]] = {}
        for event in state.events:
            if event.event_kind is ControlEventKind.ACTION_INTENT:
                intents[event.event_id] = event
                continue
            source_id = str(event.source_action_intent_event_id)
            intent = intents.get(source_id)
            if intent is None or intent.schema_version != "2.0.0":
                continue
            if (
                event.child_result_type != "research_task_action_outcome"
                or event.child_artifact is None
                or not event.child_result_id
            ):
                raise _ChildArtifactVerificationError(
                    "M4b binding does not contain one action outcome"
                )
            payload = self._control.verify_child_artifact(
                task_id=state.session.task_id,
                artifact=event.child_artifact,
            )
            outcome, artifact = self._action_outcomes.load(
                task_id=state.session.task_id,
                action_outcome_id=str(event.child_result_id),
            )
            if payload != outcome or artifact != event.child_artifact:
                raise _ChildArtifactVerificationError("M4b outcome differs from its bound Artifact")
            if (
                outcome.get("source_action_intent_event_id") != intent.event_id
                or outcome.get("source_action_intent_sha256") != _payload_sha256(intent.to_dict())
                or outcome.get("action_type") != intent.action_type.value
                or outcome.get("action_key_sha256") != intent.action_key_sha256
                or outcome.get("payload_sha256") != intent.payload_sha256
                or outcome.get("plan_id") != intent.plan_id
                or outcome.get("work_node_id") != intent.work_node_id
                or outcome.get("attempt_number") != intent.attempt_number
                or outcome.get("prior_outcome_id") != intent.prior_outcome_id
            ):
                raise _ChildArtifactVerificationError(
                    "M4b outcome provenance differs from its source intent"
                )
            release_artifact = outcome.get("execution_release_artifact")
            release_id = outcome.get("execution_release_id")
            if isinstance(release_artifact, Mapping) and isinstance(release_id, str):
                release, authoritative = self._execution_release_store.load(
                    task_id=state.session.task_id,
                    execution_release_id=release_id,
                )
                if (
                    authoritative != dict(release_artifact)
                    or release.get("plan_id") != intent.plan_id
                    or release.get("work_node_id") != intent.work_node_id
                ):
                    raise _ChildArtifactVerificationError(
                        "M4b outcome release binding is untrusted"
                    )
            retry_artifact = outcome.get("retry_decision_artifact")
            retry_id = outcome.get("retry_decision_id")
            if isinstance(retry_artifact, Mapping) and isinstance(retry_id, str):
                decision, authoritative = self._retry_decisions.load(
                    task_id=state.session.task_id,
                    retry_decision_id=retry_id,
                )
                if (
                    authoritative != dict(retry_artifact)
                    or decision.get("plan_id") != intent.plan_id
                    or decision.get("work_node_id") != intent.work_node_id
                ):
                    raise _ChildArtifactVerificationError("M4b retry decision binding is untrusted")
            source_event_id = outcome.get("source_work_node_event_id")
            if source_event_id is not None:
                plan_id = str(outcome["plan_id"])
                if plan_id not in plan_events:
                    plan_events[plan_id] = self._plan_execution_store.events(
                        task_id=state.session.task_id,
                        plan_id=plan_id,
                    )
                matches = [
                    child for child in plan_events[plan_id] if child.event_id == source_event_id
                ]
                if len(matches) != 1 or _payload_sha256(matches[0].to_dict()) != outcome.get(
                    "source_work_node_event_sha256"
                ):
                    raise _ChildArtifactVerificationError(
                        "M4b outcome source WorkNode event is untrusted"
                    )
            for source_artifact in outcome.get("source_artifacts", []):
                if not isinstance(source_artifact, Mapping):
                    raise _ChildArtifactVerificationError("M4b outcome source Artifact is invalid")
                self._control.verify_child_artifact(
                    task_id=state.session.task_id,
                    artifact=source_artifact,
                )

    def _route_a_assessment(self, decomposition: Any) -> RouteAAssessment:
        try:
            return assess_route_a(
                research_question_graph_from_payload(decomposition.question_graph),
                scientific_review_from_payload(decomposition.scientific_review),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
                evidence_registry=self._evidence_runtime_registry,
            )
        except ValueError as error:
            raise EvidenceEntryEligibilityError(f"Route A source rejected: {error}") from error

    def _snapshot(
        self,
        state: ControlState,
        *,
        phase: CoordinatorPhase,
        status: str,
        next_action: str,
        action_owner: ActionOwner,
        automatic_action_allowed: bool,
        permissions: Mapping[str, bool],
        blockers: tuple[Mapping[str, Any], ...],
        instructions: str,
        delegated_state: Mapping[str, Any] | None = None,
        next_action_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "task_id": state.session.task_id,
            "control_revision": state.control_revision,
            "phase": phase.value,
            "status": status,
            "next_action": next_action,
            "action_owner": action_owner.value,
            "automatic_action_allowed": automatic_action_allowed,
            "active_children": self._active_children(state),
            "blockers": [dict(item) for item in blockers],
            "permissions": dict(permissions),
            "delegated_state": dict(delegated_state) if delegated_state else None,
            "next_action_context": (dict(next_action_context) if next_action_context else None),
            "instructions": instructions,
        }

    def _blocked(
        self,
        state: ControlState,
        *,
        source: str,
        code: str,
        effect: str,
        detail: str | None,
        phase: CoordinatorPhase | None = None,
    ) -> dict[str, Any]:
        blocker = {
            "source": source,
            "code": code,
            "downstream_effect": effect,
        }
        if detail:
            blocker["detail"] = detail
        return self._snapshot(
            state,
            phase=phase or self._phase_from_state(state),
            status="BLOCKED",
            next_action="NONE",
            action_owner=ActionOwner.NONE,
            automatic_action_allowed=False,
            permissions=self._closed_permissions(),
            blockers=(blocker,),
            instructions=effect,
        )

    def _m4c_recovery_required(
        self,
        state: ControlState,
        *,
        code: str,
        effect: str,
        detail: str | None,
    ) -> dict[str, Any]:
        permissions = self._closed_permissions()
        permissions["control_resume_interrupted_action"] = True
        blocker = {
            "source": "WorkNodeInputBinding",
            "code": code,
            "downstream_effect": effect,
        }
        if detail:
            blocker["detail"] = detail
        return self._snapshot(
            state,
            phase=CoordinatorPhase.EXECUTION,
            status="RECOVERY_REQUIRED",
            next_action=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS.value,
            action_owner=ActionOwner.RUNTIME,
            automatic_action_allowed=False,
            permissions=permissions,
            blockers=(blocker,),
            instructions=effect,
        )

    @staticmethod
    def _closed_permissions() -> dict[str, bool]:
        return {permission: False for permission in _COORDINATOR_PERMISSIONS}

    @staticmethod
    def _active_children(state: ControlState) -> list[dict[str, Any]]:
        return [
            {
                "source_action_intent_event_id": event.source_action_intent_event_id,
                "child_result_type": event.child_result_type,
                "child_result_id": event.child_result_id,
                "child_artifact": event.child_artifact,
            }
            for event in state.events
            if event.event_kind is ControlEventKind.ACTION_BINDING
        ]

    @staticmethod
    def _phase_for_action(action: ControlAction) -> CoordinatorPhase:
        return {
            ControlAction.DECOMPOSE: CoordinatorPhase.DECOMPOSITION,
            ControlAction.AUTHOR_EVIDENCE_ENTRY: CoordinatorPhase.EVIDENCE_ENTRY,
            ControlAction.FOCUS_SELECT: CoordinatorPhase.FOCUS_SELECTION,
            ControlAction.COMPILE_FOCUSED_PLAN: CoordinatorPhase.RESEARCHER_DECISION,
            ControlAction.EXECUTE_NEXT_WORK_NODE: CoordinatorPhase.EXECUTION,
            ControlAction.FINALIZE_WORK_NODE_REVIEW: CoordinatorPhase.EXECUTION,
            ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT: (CoordinatorPhase.EXECUTION),
            ControlAction.DECIDE_WORK_NODE_RETRY: CoordinatorPhase.EXECUTION,
            ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS: (CoordinatorPhase.EXECUTION),
        }[action]

    def _phase_from_state(self, state: ControlState) -> CoordinatorPhase:
        bindings = self._bindings_by_action(state)
        if ControlAction.AUTHOR_EVIDENCE_ENTRY in bindings:
            return CoordinatorPhase.EVIDENCE_ENTRY
        if ControlAction.COMPILE_FOCUSED_PLAN in bindings:
            return CoordinatorPhase.TASK_COMPLETION
        if ControlAction.FOCUS_SELECT in bindings:
            return CoordinatorPhase.RESEARCHER_DECISION
        if ControlAction.DECOMPOSE in bindings:
            return CoordinatorPhase.FOCUS_SELECTION
        return CoordinatorPhase.DECOMPOSITION


def _required_string(payload: Mapping[str, Any], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str) or not value:
        raise _ChildArtifactVerificationError(f"Bound child Artifact is missing {field_name}")
    return value


def _assert_explicit_claim_host_adoption_authority(
    *,
    assertion: Mapping[str, Any],
    request: Mapping[str, Any],
    decision: Mapping[str, Any],
    stage_name: str,
    model_output: Mapping[str, Any],
    predecessor_host_assertion: Mapping[str, Any] | None = None,
) -> None:
    """Reject Host identity drift before the inner workflow writes a child."""

    action_type = {
        "ExplicitClaimProposal": "EXECUTE_EXPLICIT_CLAIM_PROPOSAL",
        "ExplicitClaimFormulationReview": ("EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW"),
    }.get(stage_name)
    if action_type is None:
        raise ManagedExplicitClaimResultError("Explicit Claim Host adoption stage is unsupported")
    executor = model_executor_identity(
        model_provider_label=str(assertion["model_provider_label"]),
        model_name_label=str(assertion["model_name_label"]),
        host_client_label=str(assertion["host_client_label"]),
    )
    allowed = [str(item["executor_identity_sha256"]) for item in decision["model_plan"][stage_name]]
    if (
        request.get("schema_version") != "0.4.0"
        or request.get("action_type") != action_type
        or request.get("model_executor_identity_sha256") != executor
        or request.get("approved_stage_executor_identities") != allowed
        or executor not in allowed
        or model_output.get("workflow_id") != request.get("inner_explicit_claim_workflow_id")
    ):
        raise ManagedExplicitClaimResultError(
            f"{stage_name} Host assertion differs from request authority"
        )
    if predecessor_host_assertion is not None and (
        assertion.get("host_session_label_sha256")
        == predecessor_host_assertion.get("host_session_label_sha256")
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim review reused the Proposal Host session"
        )
    provenance = model_output.get("model_provenance")
    expected_mode = {
        "Codex": "CODEX_HOST",
        "Claude Code": "CLAUDE_CODE_HOST",
    }.get(str(assertion["host_client_label"]), "OTHER_HOST")
    if not isinstance(provenance, Mapping) or (
        provenance.get("provider") != assertion["model_provider_label"]
        or provenance.get("model") != assertion["model_name_label"]
        or provenance.get("mode") != expected_mode
    ):
        raise ManagedExplicitClaimResultError(
            f"{stage_name} model provenance differs from Host assertion"
        )


def _delegated_action_owner(next_action: str) -> ActionOwner:
    if next_action == "NONE":
        return ActionOwner.NONE
    if next_action.startswith(("COMPLETE_", "SELECT_")):
        return ActionOwner.RESEARCHER
    return ActionOwner.RUNTIME


def _provider_config_identity(config: OpenAIProviderConfig) -> str:
    return _payload_sha256(
        {
            "model": config.model,
            "reasoning_effort": config.reasoning_effort,
            "max_output_tokens": config.max_output_tokens,
        }
    )


def _bind_report_id(report: Mapping[str, Any]) -> dict[str, Any]:
    try:
        proposal = json.loads(
            json.dumps(
                report,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        )
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ResearchTaskReportSemanticError("E2p report proposal is not strict JSON") from error
    if not isinstance(proposal, dict):
        raise ResearchTaskReportSemanticError("E2p report proposal must be an object")
    supplied = proposal.pop("report_id", None)
    computed = research_task_report_id(proposal)
    if supplied is not None and supplied != computed:
        raise ResearchTaskReportSemanticError(
            "E2p supplied report_id differs from canonical report content"
        )
    proposal["report_id"] = computed
    return proposal


def _payload_sha256(payload: Mapping[str, Any]) -> str:
    content = canonical_json_bytes(
        payload,
        error_type=ResearchTaskCoordinatorActionError,
        error_message="Coordinator action payload is not canonical JSON",
    )
    return hashlib.sha256(content).hexdigest()


def _default_ncbi_credential_status() -> dict[str, bool]:
    email = os.getenv("NCBI_EMAIL", "")
    return {
        "contact_email_configured": bool(
            email and "@" in email and not any(character.isspace() for character in email)
        ),
        "api_key_configured": bool(os.getenv("NCBI_API_KEY", "")),
    }


def _playbook_registry_fingerprint(registry_path: Path) -> str:
    digest = hashlib.sha256()
    try:
        files = sorted(registry_path.glob("*.json"))
        if not files:
            raise ResearchTaskCoordinatorActionError("Playbook Registry contains no JSON entries")
        for path in files:
            digest.update(path.name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    except OSError as error:
        raise ResearchTaskCoordinatorActionError(
            "Cannot fingerprint the decomposition Playbook Registry"
        ) from error
    return digest.hexdigest()


def _runtime_timestamp(now: Callable[[], datetime]) -> str:
    value = now()
    if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
        raise ResearchTaskCoordinatorActionError("Coordinator clock must return a UTC datetime")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _normalized_operator_reason(value: str | None) -> str:
    normalized = " ".join(str(value or "").split())
    if not normalized or len(normalized) > 2000:
        raise ResearchTaskCoordinatorActionError(
            "Interrupted recovery requires a concise operator reason"
        )
    return normalized


def _focused_researcher_decision_payload(
    payload: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if payload is None:
        raise ResearchTaskCoordinatorActionError(
            "Focused compilation requires a researcher decision"
        )
    boolean_fields = (
        "reviewed_all_node_exclusions",
        "reviewed_all_capability_class_gaps",
        "reviewed_all_dependency_omissions",
        "confirms_full_scope_claim_false",
        "confirms_omitted_scope_remains_uncompleted",
    )
    expected = {
        "action",
        "researcher_id",
        "decision_reason",
        "approved_experimental_capabilities",
        *boolean_fields,
    }
    if set(payload) != expected:
        raise ResearchTaskCoordinatorActionError(
            "Focused researcher decision has missing or unexpected fields"
        )
    if payload["action"] != FocusedExecutionDecisionAction.APPROVE_FOCUSED_EXECUTION:
        raise ResearchTaskCoordinatorActionError("Unsupported focused researcher decision action")
    researcher_id = payload["researcher_id"]
    decision_reason = payload["decision_reason"]
    if not isinstance(researcher_id, str) or not researcher_id.strip():
        raise ResearchTaskCoordinatorActionError("researcher_id is required")
    if not isinstance(decision_reason, str) or not decision_reason.strip():
        raise ResearchTaskCoordinatorActionError("decision_reason is required")
    for field in boolean_fields:
        if not isinstance(payload[field], bool):
            raise ResearchTaskCoordinatorActionError(
                f"Focused researcher attestation must be boolean: {field}"
            )
        if not payload[field]:
            raise ResearchTaskCoordinatorActionError(
                f"Focused researcher attestation must be true: {field}"
            )
    approvals = payload["approved_experimental_capabilities"]
    if not isinstance(approvals, list) or any(
        not isinstance(item, str) or not item.strip() for item in approvals
    ):
        raise ResearchTaskCoordinatorActionError(
            "approved_experimental_capabilities must be an array of strings"
        )
    normalized_approvals = sorted(item.strip() for item in approvals)
    if len(set(normalized_approvals)) != len(normalized_approvals):
        raise ResearchTaskCoordinatorActionError(
            "approved_experimental_capabilities must not contain duplicates"
        )
    return {
        "action": FocusedExecutionDecisionAction.APPROVE_FOCUSED_EXECUTION.value,
        "researcher_id": researcher_id.strip(),
        "decision_reason": decision_reason.strip(),
        **{field: payload[field] for field in boolean_fields},
        "approved_experimental_capabilities": normalized_approvals,
    }


def _validate_focused_decision_against_candidate(
    payload: Mapping[str, Any],
    *,
    candidate: Any,
) -> None:
    if str(payload["researcher_id"]).casefold() == str(candidate.proposed_by).strip().casefold():
        raise ResearchTaskCoordinatorActionError(
            "Focused proposal author cannot approve the same focus"
        )
    required_approvals = sorted(
        f"{selection.capability_id}@{selection.version}"
        for selection in candidate.selections
        if selection.maturity == "EXPERIMENTAL"
    )
    if list(payload["approved_experimental_capabilities"]) != required_approvals:
        raise ResearchTaskCoordinatorActionError(
            "Experimental Capability approvals must exactly match the focused candidate"
        )


def _focused_researcher_decision_kwargs(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "researcher_id": str(payload["researcher_id"]),
        "decision_reason": str(payload["decision_reason"]),
        "reviewed_all_node_exclusions": bool(payload["reviewed_all_node_exclusions"]),
        "reviewed_all_capability_class_gaps": bool(payload["reviewed_all_capability_class_gaps"]),
        "reviewed_all_dependency_omissions": bool(payload["reviewed_all_dependency_omissions"]),
        "confirms_full_scope_claim_false": bool(payload["confirms_full_scope_claim_false"]),
        "confirms_omitted_scope_remains_uncompleted": bool(
            payload["confirms_omitted_scope_remains_uncompleted"]
        ),
        "approved_experimental_capabilities": tuple(
            str(item) for item in payload["approved_experimental_capabilities"]
        ),
    }


def _required_action_string(payload: Mapping[str, Any], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str) or not value:
        raise ResearchTaskCoordinatorActionError(
            f"Coordinator child result is missing {field_name}"
        )
    return value
