"""Host-model bridge for structured scientific decomposition."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.analysis.result_admission import (
    AnalysisResultAdmissionWorkflow,
)
from pca_research_agent.capabilities.registry import (
    CapabilityRegistry,
    CapabilityRegistryError,
)
from pca_research_agent.capabilities.retriever import (
    CapabilityRetrievalError,
    CapabilityRetriever,
)
from pca_research_agent.contract_errors import key_error
from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskCoordinator,
)
from pca_research_agent.coordinator.model_handoff import (
    ModelActionHandoffError,
    ResearchTaskModelActionStore,
    model_executor_identity,
)
from pca_research_agent.coordinator.task_completion_actions import (
    HISTORICAL_COORDINATOR_CONTRACT_VERSION,
)
from pca_research_agent.decomposition.clarification import apply_clarification
from pca_research_agent.decomposition.composer import (
    PlaybookQuestionComposer,
    QuestionGraphCompositionError,
    StructuredQuestionGraphComposer,
)
from pca_research_agent.decomposition.data_catalog import resources_for_intent
from pca_research_agent.decomposition.execution_constraints import (
    execution_constraint_block_message,
    requires_dataset_passport_verification,
)
from pca_research_agent.decomposition.intake_grounding import (
    assessment_request,
    missing_clarification_fields,
    personal_clinical_wording,
    validate_assessment,
    validate_subjects,
)
from pca_research_agent.decomposition.intent import (
    IntentExtractionError,
    StructuredResearchIntentExtractor,
)
from pca_research_agent.decomposition.knowledge import annotate_candidates, knowledge_for_intent
from pca_research_agent.decomposition.models import ResearchQuestionGraph
from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionOrchestrationError,
    OpenAIDecompositionOrchestrator,
)
from pca_research_agent.decomposition.playbooks import PlaybookRegistryError
from pca_research_agent.decomposition.prompts import (
    RESEARCH_INTENT_SYSTEM_RULES,
    SCIENTIFIC_DECOMPOSER_SYSTEM_RULES,
    question_graph_request_payload,
)
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.dispatcher.gates import normalize_input
from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DispatchDecision,
    DispatchRequest,
    DispatchStatus,
    InputMode,
)
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.evidence.appraisal_dossier import (
    AppraisalTargetDossierWorkflow,
)
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.body_evidence import (
    BodyEvidenceAssemblyWorkflow,
)
from pca_research_agent.evidence.certainty import (
    EvidenceCertaintyWorkflow,
)
from pca_research_agent.evidence.citations import PubMedCitationVerifier
from pca_research_agent.evidence.claim_admission import (
    ClaimLedgerAdmissionWorkflow,
)
from pca_research_agent.evidence.claim_direction import (
    PubMedClaimDirectionWorkflow,
)
from pca_research_agent.evidence.domain_adjudication import (
    ROBINSEDomainAdjudicationWorkflow,
)
from pca_research_agent.evidence.domain_appraisal import (
    ROBINSEDomainAppraisalWorkflow,
)
from pca_research_agent.evidence.entry import (
    EVIDENCE_ENTRY_REVIEW_DIMENSIONS,
    EvidenceEntryCandidate,
    EvidenceEntryCandidateError,
    EvidenceEntryEligibilityError,
    EvidenceEntryEligibleLane,
    EvidenceEntryReviewError,
    EvidenceEntryReviewStatus,
    build_evidence_entry_candidate,
    build_evidence_entry_scientific_review,
    evidence_entry_candidate_from_dict,
    evidence_entry_runtime_eligible_lanes,
)
from pca_research_agent.evidence.entry_store import (
    EvidenceEntryBundleStore,
    EvidenceEntryBundleStoreError,
)
from pca_research_agent.evidence.evidence_appraisal import (
    PubMedEvidenceAppraisalWorkflow,
)
from pca_research_agent.evidence.explicit_claim import (
    PubMedExplicitClaimBindingWorkflow,
)
from pca_research_agent.evidence.external_appraisal_import import (
    ExternalPrognosticAppraisalImportWorkflow,
)
from pca_research_agent.evidence.full_text import (
    PubMedFullTextMethodWorkflow,
)
from pca_research_agent.evidence.managed_explicit_claim_policy import (
    CoordinatorManagedClaimLineagePolicy,
)
from pca_research_agent.evidence.managed_policy import CoordinatorManagedEvidencePolicy
from pca_research_agent.evidence.method_materials import (
    HTTPMethodMaterialDownloadClient,
    OfficialMethodMaterialWorkflow,
)
from pca_research_agent.evidence.models import (
    PubMedSearchRequest,
    QuestionBoundPubMedSearchRequest,
)
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter
from pca_research_agent.evidence.relevance import PubMedRelevanceWorkflow
from pca_research_agent.evidence.runtime_registry import (
    EvidenceRuntimeRegistry,
    EvidenceRuntimeRegistryError,
)
from pca_research_agent.evidence.synthesis import (
    EvidenceSynthesisWorkflow,
)
from pca_research_agent.inference.admission import (
    CrossSourceInferenceAdmissionWorkflow,
)
from pca_research_agent.planning.builder import (
    CapabilitySelection,
    ResearchPlanBuilder,
)
from pca_research_agent.planning.evidence_materialization_validation import (
    EvidenceMaterializationValidationRequest,
    EvidenceMaterializationValidationStore,
)
from pca_research_agent.planning.evidence_plan_candidate import (
    evidence_aware_plan_candidate_request_from_payload,
)
from pca_research_agent.planning.evidence_plan_researcher_approval import (
    EvidencePlanResearcherApprovalGate,
)
from pca_research_agent.planning.evidence_plan_review import (
    EvidencePlanScientificReviewWorkflow,
)
from pca_research_agent.planning.evidence_plan_v5 import (
    EvidencePlanV5Request,
    EvidencePlanV5Workflow,
)
from pca_research_agent.planning.focus import (
    FocusCapabilitySelection,
    FocusedExecutionDecisionAction,
    FocusedPlanCompiler,
    FocusedPlanError,
    FocusedPlanReviewer,
    focused_plan_runtime_blocking_execution_constraints,
    focused_plan_runtime_eligible_selections,
    research_question_graph_from_payload,
    scientific_review_from_payload,
)
from pca_research_agent.planning.focus_orchestration import (
    OpenAIFocusedPlanOrchestrationError,
    OpenAIFocusedPlanOrchestrator,
)
from pca_research_agent.planning.focus_prompts import (
    focused_plan_selection_request_payload,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationBundle,
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
    FocusedPlanEntryStore,
)
from pca_research_agent.planning.models import (
    PlanStatus,
    ReplanTrigger,
    WorkNodeStatus,
)
from pca_research_agent.planning.replan_authoring import (
    ReplanAuthoringReadinessError,
    ReplanAuthoringReadinessPacketBuilder,
    ReplanAuthoringReadinessStore,
)
from pca_research_agent.planning.replan_candidate import (
    ReplanCandidateCompiler,
    ReplanCandidateError,
    ReplanCandidateStore,
    replan_selections_from_payload,
)
from pca_research_agent.planning.replan_decision import (
    ReplanResearcherDecisionError,
    ReplanResearcherDecisionStore,
    replan_researcher_decision_from_payload,
)
from pca_research_agent.planning.replan_recommendation import (
    OpenAIReplanRecommendationError,
    OpenAIReplanRecommendationOrchestrator,
    ReplanRecommendationNotReadyError,
    replan_denied_authority,
)
from pca_research_agent.planning.replan_review import (
    ReplanReviewError,
    ReplanReviewPacketBuilder,
    ReplanReviewStore,
    replan_review_from_payload,
)
from pca_research_agent.planning.replan_successor import (
    ReplanSuccessorAuthorizationError,
    ReplanSuccessorAuthorizer,
)
from pca_research_agent.planning.research_orchestration import (
    OpenAIResearchPlanningOrchestrationError,
    OpenAIResearchPlanningOrchestrator,
)
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.providers import (
    OpenAIFocusedPlanReviewClient,
    OpenAIFocusedPlanSelectionClient,
    OpenAIProviderCallError,
    OpenAIProviderConfig,
    OpenAIProviderConfigurationError,
    OpenAIQuestionGraphClient,
    OpenAIScientificReviewClient,
    ProviderCallStoreError,
)
from pca_research_agent.reporting.analysis_result_consumption import (
    AnalysisResultReportConsumptionWorkflow,
)
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionWorkflow,
)
from pca_research_agent.reporting.combined_research_report_assembly import (
    CombinedResearchReportAssemblyWorkflow,
)
from pca_research_agent.reporting.inference_hypothesis_consumption import (
    InferenceHypothesisReportConsumptionWorkflow,
)
from pca_research_agent.reporting.integrated_research_report_assembly import (
    IntegratedResearchReportAssemblyWorkflow,
)
from pca_research_agent.reporting.research_report_assembly import (
    ResearchReportAssemblyWorkflow,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.review.models import ScientificReview, ScientificReviewStatus
from pca_research_agent.review.service import ScientificReviewer, ScientificReviewError
from pca_research_agent.runtime.events import RunEventError
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.security.identity_adapter_registry import IdentityAdapterRegistry
from pca_research_agent.security.identity_assurance import IdentityAssurancePolicyCatalog
from pca_research_agent.security.identity_policy_selection import (
    IdentityPolicySelectionValidator,
)
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicationError,
    ExecutionCoverageAdjudicator,
)
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalError,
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
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
    DeliveryScopeContractError,
)
from pca_research_agent.task_completion.focused_delivery_scope import (
    FocusedDeliveryScopeAdapter,
    FocusedDeliveryScopeAdapterError,
)
from pca_research_agent.task_completion.report_validation import (
    ResearchTaskReportSemanticError,
    research_task_report_id,
)
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflow,
    ResearchTaskReportWorkflowError,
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
    ResearchTaskTerminalDecisionWorkflow,
)
from pca_research_agent.task_completion.versioning import (
    DeliveryScopeContractVersionCompiler,
    DeliveryScopeContractVersionError,
)
from pca_research_agent.updates.lifelines_profile import (
    LifelinesCoxCrosscheckProfile,
    LifelinesCoxCrosscheckProfileV2,
)
from pca_research_agent.updates.models import ArtifactReference, UpdateKind
from pca_research_agent.updates.service import CandidateBuilder
from pca_research_agent.updates.store import CandidateUpdateStore


class _IntakeCandidateComposer(PlaybookQuestionComposer):
    """Expose complete selected playbooks so host selection retains prerequisites.

    Focused fallback filtering can remove prerequisite axes before dependency
    closure. Only this new entry exposes all axes; legacy behavior is unchanged.
    """

    def compose(self, intent, playbooks):
        return super().compose(replace(intent, task_mode="BROAD_RESEARCH"), playbooks)


class _StaticIntentClient:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = payload

    def extract_research_intent(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        del payload
        return self._payload


class _IntakeIntentExtractor(StructuredResearchIntentExtractor):
    """Bind clarification identity to all validated fields, not just raw text."""

    def extract(self, request, normalized_text, dispatch):
        intent = super().extract(request, normalized_text, dispatch)
        payload = intent.to_dict()
        payload.pop("intent_id")
        return replace(intent, intent_id="intent_" + _host_payload_sha256(payload)[:16])


class _StaticQuestionGraphClient:
    def __init__(self, selected_nodes: list[Mapping[str, Any]]) -> None:
        self._selected_nodes = selected_nodes

    def compose_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        del payload
        return {"selected_nodes": self._selected_nodes}


class _StaticScientificReviewClient:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = payload

    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        del payload
        return self._payload


class E2nHostBridgeError(RuntimeError):
    """Raised when the E2n product entrypoint rejects a domain input."""


class FocusedPlanHostBridgeError(RuntimeError):
    """Raised when the focused-plan product entrypoint rejects a domain input."""


class EvidenceEntryHostBridgeError(RuntimeError):
    """Raised when the prospective Evidence-entry boundary rejects an input."""


class E2oHostBridgeError(RuntimeError):
    """Raised when the E2o product entrypoint rejects a domain input."""


class E2pHostBridgeError(RuntimeError):
    """Raised when the E2p product entrypoint rejects a domain input."""


class TaskCompletionStateHostBridgeError(RuntimeError):
    """Raised when read-only E2n-E2q state discovery cannot be trusted."""


class CodexHostBridge:
    """Expose deterministic and explicitly selected provider runtime stages."""

    def __init__(
        self,
        registry_path: Path | None = None,
        *,
        e2n_runs_root: Path | None = None,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        if workflow_registry is not None and capability_registry is None:
            raise ValueError("A custom AnalysisWorkflowRegistry requires its CapabilityRegistry")
        self._registry_path = registry_path
        self._e2n_runs_root_override = (
            e2n_runs_root.expanduser().resolve() if e2n_runs_root is not None else None
        )
        self._dispatcher = Dispatcher()
        self._capability_registry = capability_registry or CapabilityRegistry(
            playbook_registry_path=registry_path,
        )
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )

    def dispatch(
        self,
        text: str,
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
    ) -> dict[str, Any]:
        request = _request(text, input_mode, context)
        return self._dispatcher.dispatch(request).to_dict()

    def start_research_task(
        self,
        task_id: str,
        text: str,
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        coordinator_contract_version: str = HISTORICAL_COORDINATOR_CONTRACT_VERSION,
    ) -> dict[str, Any]:
        """Start one immutable product task and return its current route."""

        return self._research_task_coordinator().start(
            task_id=task_id,
            raw_request=text,
            input_mode=input_mode,
            conversation_context=context,
            coordinator_contract_version=coordinator_contract_version,
        )

    def research_task_state(self, task_id: str) -> dict[str, Any]:
        """Read the verified current task route without changing child state."""

        return self._research_task_coordinator().inspect(task_id=task_id)

    def prepare_research_task_model_action(
        self,
        task_id: str,
        expected_control_revision: int,
        action_type: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one exact Codex Host model action without a Provider API key."""

        return self._research_task_coordinator().prepare_research_task_model_action(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            action_type=ControlAction(action_type),
            executor_assertion=executor_assertion,
        )

    def adopt_research_task_model_action_result(
        self,
        task_id: str,
        expected_control_revision: int,
        action_type: str,
        action_key_sha256: str,
        child_result_id: str,
        stage_receipts: Sequence[Mapping[str, Any]],
        structured_result: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Adopt one exact attempt-bound Host child into task control.

        Historical actions use ``child_result_id``. M5 semantic-dispatch and
        task-completion model actions use an empty child ID and one locally
        validated structured result; the Coordinator derives and binds the
        immutable child identity.
        """

        return self._research_task_coordinator().adopt_research_task_model_action_result(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            action_type=ControlAction(action_type),
            action_key_sha256=action_key_sha256,
            child_result_id=child_result_id,
            stage_receipts=list(stage_receipts),
            structured_result=structured_result,
        )

    def prepare_research_task_evidence_entry(
        self,
        task_id: str,
        expected_control_revision: int,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one exact M4f Host authoring attempt without network access."""

        return self._research_task_coordinator().prepare_research_task_evidence_entry(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            executor_assertion=executor_assertion,
        )

    def adopt_research_task_evidence_entry(
        self,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        evidence_entry_bundle_id: str,
        stage_receipts: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Adopt one exact approved M4f bundle and stop before network work."""

        return self._research_task_coordinator().adopt_research_task_evidence_entry(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            expected_action_key_sha256=expected_action_key_sha256,
            evidence_entry_bundle_id=evidence_entry_bundle_id,
            stage_receipts=list(stage_receipts),
        )

    def decide_research_task_evidence_network(
        self,
        task_id: str,
        expected_control_revision: int,
        evidence_entry_bundle_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record one exact APPROVE or REJECT decision; this call does not use network."""

        return self._research_task_coordinator().decide_research_task_evidence_network(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            evidence_entry_bundle_id=evidence_entry_bundle_id,
            researcher_decision=researcher_decision,
        )

    def execute_research_task_evidence_search_citation(
        self,
        task_id: str,
        expected_control_revision: int,
        expected_execution_release_sha256: str,
    ) -> dict[str, Any]:
        """Run only the exact approved M4g Search-to-Citation release."""

        return self._research_task_coordinator().execute_research_task_evidence_search_citation(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            expected_execution_release_sha256=(expected_execution_release_sha256),
        )

    def resume_research_task_evidence_network_attempt(
        self,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        recovery_decision: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Adopt exact results or apply one explicit repeat authorization."""

        return self._research_task_coordinator().resume_research_task_evidence_network_attempt(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            expected_action_key_sha256=expected_action_key_sha256,
            recovery_decision=recovery_decision,
        )

    def prepare_research_task_relevance_entry(
        self,
        task_id: str,
    ) -> dict[str, Any]:
        """Freeze the verified M4h abstracts; do not authorize model access."""

        return self._research_task_coordinator().prepare_research_task_relevance_entry(
            task_id=task_id,
        )

    def decide_research_task_relevance_model_access(
        self,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Approve or reject exact abstract disclosure without invoking a model."""

        return self._research_task_coordinator().decide_research_task_relevance_model_access(
            task_id=task_id,
            researcher_decision=researcher_decision,
        )

    def cancel_research_task_relevance_model_access(
        self,
        task_id: str,
        cancellation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Permanently cancel an unconsumed Relevance model-access release."""

        return self._research_task_coordinator().cancel_research_task_relevance_model_access(
            task_id=task_id,
            cancellation=cancellation,
        )

    def prepare_research_task_relevance_proposal_action(
        self,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Consume one approved release and prepare only the Proposal request."""

        return self._research_task_coordinator().prepare_research_task_relevance_proposal_action(
            task_id=task_id,
            executor_assertion=executor_assertion,
        )

    def record_research_task_relevance_proposal_result(
        self,
        task_id: str,
        proposal_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt one Proposal; the coordinator creates the deterministic check."""

        return self._research_task_coordinator().record_research_task_relevance_proposal_result(
            task_id=task_id,
            proposal_output=proposal_output,
            host_assertion=host_assertion,
        )

    def prepare_research_task_relevance_scientific_review_action(
        self,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one Proposal-blind scientific-review request."""

        return self._research_task_coordinator().prepare_research_task_relevance_scientific_review_action(
            task_id=task_id,
            executor_assertion=executor_assertion,
        )

    def record_research_task_relevance_scientific_review_result(
        self,
        task_id: str,
        blind_assessment_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt one blind assessment and bind its deterministic result."""

        return self._research_task_coordinator().record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=blind_assessment_output,
            host_assertion=host_assertion,
        )

    def decide_research_task_relevance_result(
        self,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Accept or reject one exact managed Relevance result."""

        return self._research_task_coordinator().decide_research_task_relevance_result(
            task_id=task_id,
            researcher_decision=researcher_decision,
        )

    def record_research_task_relevance_attempt_failure(
        self,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        failure_report: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Permanently hard-block one unrecoverable Proposal or review action."""

        return self._research_task_coordinator().record_research_task_relevance_attempt_failure(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            expected_action_key_sha256=expected_action_key_sha256,
            failure_report=failure_report,
        )

    def prepare_research_task_explicit_claim_entry(self, task_id: str) -> dict[str, Any]:
        """Bind an accepted M4i result locally; do not authorize a model."""

        return self._research_task_coordinator().prepare_research_task_explicit_claim_entry(
            task_id=task_id
        )

    def decide_research_task_explicit_claim_model_access(
        self, task_id: str, researcher_decision: Mapping[str, Any]
    ) -> dict[str, Any]:
        return self._research_task_coordinator().decide_research_task_explicit_claim_model_access(
            task_id=task_id, researcher_decision=researcher_decision
        )

    def cancel_research_task_explicit_claim_model_access(
        self, task_id: str, cancellation: Mapping[str, Any]
    ) -> dict[str, Any]:
        return self._research_task_coordinator().cancel_research_task_explicit_claim_model_access(
            task_id=task_id, cancellation=cancellation
        )

    def prepare_research_task_explicit_claim_proposal_action(
        self, task_id: str, executor_assertion: Mapping[str, Any]
    ) -> dict[str, Any]:
        return (
            self._research_task_coordinator().prepare_research_task_explicit_claim_proposal_action(
                task_id=task_id, executor_assertion=executor_assertion
            )
        )

    def record_research_task_explicit_claim_proposal_result(
        self,
        task_id: str,
        proposal_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        return (
            self._research_task_coordinator().record_research_task_explicit_claim_proposal_result(
                task_id=task_id,
                proposal_output=proposal_output,
                host_assertion=host_assertion,
            )
        )

    def prepare_research_task_explicit_claim_formulation_review_action(
        self, task_id: str, executor_assertion: Mapping[str, Any]
    ) -> dict[str, Any]:
        return self._research_task_coordinator().prepare_research_task_explicit_claim_formulation_review_action(
            task_id=task_id, executor_assertion=executor_assertion
        )

    def record_research_task_explicit_claim_formulation_review_result(
        self,
        task_id: str,
        review_output: Mapping[str, Any],
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        return self._research_task_coordinator().record_research_task_explicit_claim_formulation_review_result(
            task_id=task_id,
            review_output=review_output,
            host_assertion=host_assertion,
        )

    def decide_research_task_explicit_claim_result(
        self, task_id: str, researcher_decision: Mapping[str, Any]
    ) -> dict[str, Any]:
        return self._research_task_coordinator().decide_research_task_explicit_claim_result(
            task_id=task_id, researcher_decision=researcher_decision
        )

    def prepare_research_task_claim_direction_entry(self, task_id: str) -> dict[str, Any]:
        """Prepare the exact offline M4k entry; do not call a model."""

        return self._research_task_coordinator().prepare_research_task_claim_direction_entry(
            task_id=task_id
        )

    def decide_research_task_claim_direction_model_access(
        self,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record exact bounded M4k model authority without calling a model."""

        return self._research_task_coordinator().decide_research_task_claim_direction_model_access(
            task_id=task_id,
            researcher_decision=researcher_decision,
        )

    def cancel_research_task_claim_direction_model_access(
        self,
        task_id: str,
        cancellation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Cancel an approved M4k release before any attempt starts."""

        return self._research_task_coordinator().cancel_research_task_claim_direction_model_access(
            task_id=task_id,
            cancellation=cancellation,
        )

    def prepare_research_task_claim_direction_proposal_action(
        self,
        task_id: str,
        executor_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare one single-use M4k Proposal attempt without running a model."""

        return (
            self._research_task_coordinator().prepare_research_task_claim_direction_proposal_action(
                task_id=task_id,
                executor_assertion=executor_assertion,
            )
        )

    def record_research_task_claim_direction_proposal_result(
        self,
        task_id: str,
        proposal_output: Mapping[str, Any] | str,
        host_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Adopt one valid whole Proposal batch or record its rejected attempt."""

        return (
            self._research_task_coordinator().record_research_task_claim_direction_proposal_result(
                task_id=task_id,
                proposal_output=proposal_output,
                host_assertion=host_assertion,
            )
        )

    def prepare_research_task_claim_direction_review_action(
        self,
        task_id: str,
        executor_assertion: Mapping[str, Any],
        host_runtime_observation: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Prepare one single-use independent M4k Review attempt."""

        return (
            self._research_task_coordinator().prepare_research_task_claim_direction_review_action(
                task_id=task_id,
                executor_assertion=executor_assertion,
                host_runtime_observation=host_runtime_observation,
            )
        )

    def record_research_task_claim_direction_review_result(
        self,
        task_id: str,
        review_output: Mapping[str, Any] | str,
        host_assertion: Mapping[str, Any],
        host_runtime_usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Adopt one valid whole Review batch or record its rejected attempt."""

        return self._research_task_coordinator().record_research_task_claim_direction_review_result(
            task_id=task_id,
            review_output=review_output,
            host_assertion=host_assertion,
            host_runtime_usage=host_runtime_usage,
        )

    def decide_research_task_claim_direction_result(
        self,
        task_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Accept or reject the exact M4k result without running Appraisal."""

        return self._research_task_coordinator().decide_research_task_claim_direction_result(
            task_id=task_id,
            researcher_decision=researcher_decision,
        )

    def record_research_task_claim_direction_attempt_failure(
        self,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        failure_report: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Hard-block one unrecoverable M4k Host action without a fake receipt."""

        return (
            self._research_task_coordinator().record_research_task_claim_direction_attempt_failure(
                task_id=task_id,
                expected_control_revision=expected_control_revision,
                expected_action_key_sha256=expected_action_key_sha256,
                failure_report=failure_report,
            )
        )

    def record_research_task_explicit_claim_attempt_failure(
        self,
        task_id: str,
        expected_control_revision: int,
        expected_action_key_sha256: str,
        failure_report: Mapping[str, Any],
    ) -> dict[str, Any]:
        return (
            self._research_task_coordinator().record_research_task_explicit_claim_attempt_failure(
                task_id=task_id,
                expected_control_revision=expected_control_revision,
                expected_action_key_sha256=expected_action_key_sha256,
                failure_report=failure_report,
            )
        )

    def propose_evidence_entry(
        self,
        task_id: str,
        decomposition_bundle_id: str,
        selected_question_node_id: str,
        query: str,
        retmax: int,
        sort: str,
        query_rationale: str,
        entity_query_clause: str,
        included_concepts: Sequence[str],
        explicit_exclusions: Sequence[str],
        unresolved_context_handling: str,
        host_model_action_source_binding: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build one deterministic, non-executable Evidence-entry candidate."""

        try:
            candidate, eligible_lanes, host_request = self._build_current_evidence_entry_candidate(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                selected_question_node_id=selected_question_node_id,
                query=query,
                retmax=retmax,
                sort=sort,
                query_rationale=query_rationale,
                entity_query_clause=entity_query_clause,
                included_concepts=tuple(included_concepts),
                explicit_exclusions=tuple(explicit_exclusions),
                unresolved_context_handling=unresolved_context_handling,
                host_model_action_source_binding=(host_model_action_source_binding),
            )
        except (
            CapabilityRetrievalError,
            EvidenceEntryCandidateError,
            EvidenceEntryEligibilityError,
            EvidenceRuntimeRegistryError,
            TaskDecompositionBundleStoreError,
            FocusedPlanError,
            E2nHostBridgeError,
        ) as error:
            raise EvidenceEntryHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        candidate_payload = candidate.to_dict()
        candidate_payload_sha256 = _host_payload_sha256(candidate_payload)
        return {
            "schema_version": "0.1.0",
            "status": "EVIDENCE_ENTRY_SCIENTIFIC_REVIEW_REQUIRED",
            "task_id": task_id,
            "candidate_id": candidate.candidate_id,
            "candidate": candidate_payload,
            "candidate_payload_sha256": candidate_payload_sha256,
            "host_model_action_source_binding": dict(candidate.host_model_action_source_binding),
            "model_request": {
                "schema_version": "0.1.0",
                "review_target": "PROSPECTIVE_EVIDENCE_ENTRY",
                "candidate": candidate_payload,
                "source_question_node": dict(candidate.selected_question_node),
                "allowed_claim_level": candidate.selected_question_node["allowed_claim_level"],
                "unresolved_context_snapshot": dict(candidate.unresolved_context_snapshot),
                "visible_omissions": dict(candidate.visible_omissions),
                "evidence_entry_eligible_lanes": [lane.to_dict() for lane in eligible_lanes],
                "registry_identities": {
                    "capability_registry": candidate.capability_registry_sha256,
                    "selection_policy_registry": (candidate.selection_policy_registry_sha256),
                    "playbook_registry": candidate.playbook_registry_sha256,
                    "evidence_runtime_registry": (candidate.evidence_runtime_registry_sha256),
                },
                "required_dimensions": list(EVIDENCE_ENTRY_REVIEW_DIMENSIONS),
                "rules": [
                    "Review only the proposed Search-to-Citation entry.",
                    "Do not judge NEPC facts, article quality, or evidence certainty.",
                    "Do not authorize network access or claim full-scope coverage.",
                    "Return every required dimension exactly once.",
                ],
            },
            "host_stage_receipt_basis": {
                "stage_name": "EvidenceEntryCandidate",
                "host_tool_name": "propose_evidence_entry",
                "host_bridge_contract_version": "m4f-0.1.0",
                "source_payload_sha256": host_request["context_payload_sha256"],
                "predecessor_result_sha256": None,
                "structured_result_sha256": candidate_payload_sha256,
            },
            "instructions": (
                "Review the exact candidate bytes against all seven required dimensions, "
                "then call finalize_evidence_entry_review. No PubMed or other network "
                "operation is authorized by this candidate."
            ),
        }

    def finalize_evidence_entry_review(
        self,
        task_id: str,
        candidate: Mapping[str, Any],
        scientific_review: Mapping[str, Any],
        reviewer_session_id: str,
        reviewer_assertion: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate one dedicated review and persist only an approved exact bundle."""

        try:
            typed_candidate = evidence_entry_candidate_from_dict(dict(candidate))
            current_candidate, _, _ = self._build_current_evidence_entry_candidate(
                task_id=task_id,
                decomposition_bundle_id=(typed_candidate.source_decomposition_bundle_id),
                selected_question_node_id=(str(typed_candidate.selected_question_node["node_id"])),
                query=typed_candidate.query,
                retmax=typed_candidate.retmax,
                sort=typed_candidate.sort,
                query_rationale=typed_candidate.query_rationale,
                entity_query_clause=typed_candidate.entity_query_clause,
                included_concepts=typed_candidate.included_concepts,
                explicit_exclusions=typed_candidate.explicit_exclusions,
                unresolved_context_handling=(typed_candidate.unresolved_context_handling),
                host_model_action_source_binding=(typed_candidate.host_model_action_source_binding),
            )
            if current_candidate != typed_candidate:
                raise EvidenceEntryCandidateError(
                    "Evidence-entry candidate differs from current authoritative sources"
                )
            reviewer_identity = _host_executor_assertion_identity(reviewer_assertion)
            review = build_evidence_entry_scientific_review(
                candidate=typed_candidate,
                payload=dict(scientific_review),
                reviewer_session_id=reviewer_session_id,
                reviewer_model_executor_identity_sha256=reviewer_identity,
            )
            if review.status is not EvidenceEntryReviewStatus.APPROVED:
                return {
                    "schema_version": "0.1.0",
                    "status": (
                        "EVIDENCE_ENTRY_REVISION_REQUIRED"
                        if review.status is EvidenceEntryReviewStatus.REVISION_REQUIRED
                        else "EVIDENCE_ENTRY_BLOCKED"
                    ),
                    "task_id": task_id,
                    "candidate_id": typed_candidate.candidate_id,
                    "scientific_review": review.to_dict(),
                    "evidence_entry_bundle_id": None,
                    "network_execution_authorized": False,
                    "instructions": (
                        "No bundle was persisted. Revise the candidate under the same "
                        "prepared Host attempt and submit a new review before adoption; "
                        "this result does not authorize PubMed execution."
                    ),
                }
            bundle = EvidenceEntryBundleStore(self._e2n_runs_root()).persist(
                task_id=task_id,
                candidate=typed_candidate,
                scientific_review=review,
            )
        except (
            CapabilityRetrievalError,
            EvidenceEntryBundleStoreError,
            EvidenceEntryCandidateError,
            EvidenceEntryEligibilityError,
            EvidenceEntryReviewError,
            EvidenceRuntimeRegistryError,
            TaskDecompositionBundleStoreError,
            FocusedPlanError,
            E2nHostBridgeError,
            KeyError,
        ) as error:
            raise EvidenceEntryHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        candidate_artifact = bundle.manifest["candidate_artifact"]
        return {
            "schema_version": "0.1.0",
            "status": "EVIDENCE_ENTRY_RESEARCHER_DECISION_REQUIRED",
            "task_id": task_id,
            "candidate_id": typed_candidate.candidate_id,
            "scientific_review_id": review.review_id,
            "evidence_entry_bundle_id": bundle.evidence_entry_bundle_id,
            "manifest_artifact": bundle.manifest_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "host_model_action_source_binding": dict(bundle.host_model_action_source_binding),
            "network_execution_authorized": False,
            "full_scope_claim": False,
            "host_stage_receipt_basis": {
                "stage_name": "EvidenceEntryScientificReview",
                "host_tool_name": "finalize_evidence_entry_review",
                "host_bridge_contract_version": "m4f-0.1.0",
                "source_payload_sha256": candidate_artifact["sha256"],
                "predecessor_result_sha256": candidate_artifact["sha256"],
                "structured_result_sha256": (bundle.artifact_index_artifact["sha256"]),
            },
            "instructions": (
                "Adopt this exact bundle through adopt_research_task_evidence_entry. "
                "Adoption stops for researcher decision and still authorizes no network work."
            ),
        }

    def advance_research_task(
        self,
        task_id: str,
        expected_control_revision: int,
        action_type: str,
        *,
        provider_config: OpenAIProviderConfig | None = None,
        researcher_decision: Mapping[str, Any] | None = None,
        operator_reason: str | None = None,
        retry_decision: Mapping[str, Any] | None = None,
        review_payload: Mapping[str, Any] | None = None,
        expected_action_key_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Advance or recover exactly one authorized task-control action."""

        return self._research_task_coordinator().advance(
            task_id=task_id,
            expected_control_revision=expected_control_revision,
            action_type=ControlAction(action_type),
            provider_config=provider_config,
            researcher_decision=researcher_decision,
            operator_reason=operator_reason,
            retry_decision=retry_decision,
            review_payload=review_payload,
            expected_action_key_sha256=expected_action_key_sha256,
        )

    def _research_task_coordinator(self) -> ResearchTaskCoordinator:
        return ResearchTaskCoordinator(
            self._e2n_runs_root(),
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            registry_path=self._registry_path,
        )

    def _host_model_action_request(
        self,
        source_binding: Mapping[str, Any],
        *,
        expected_action: str,
    ) -> dict[str, Any]:
        binding = dict(source_binding)
        try:
            request, artifact = ResearchTaskModelActionStore(self._e2n_runs_root()).load_request(
                task_id=str(binding["task_id"]),
                model_action_request_id=str(binding["model_action_request_id"]),
            )
        except (KeyError, ModelActionHandoffError) as error:
            raise E2nHostBridgeError(
                "Host source binding does not resolve to an immutable model request"
            ) from error
        if (
            binding.get("source_type") != "CODEX_HOST_HANDOFF"
            or binding.get("action_type") != expected_action
            or request.get("action_type") != expected_action
            or request.get("task_id") != binding.get("task_id")
            or request.get("action_key_sha256") != binding.get("expected_action_key_sha256")
            or request.get("child_attempt_label") != binding.get("child_attempt_label")
            or request.get("model_action_request_id") != binding.get("model_action_request_id")
            or artifact != binding.get("model_action_request_artifact")
        ):
            raise E2nHostBridgeError("Host source binding differs from its immutable model request")
        return request

    def research_task_intake(
        self,
        text: str,
        research_intent: Mapping[str, Any] | None = None,
        selected_nodes: list[Mapping[str, Any]] | None = None,
        *,
        source_assessment: Mapping[str, Any] | None = None,
        clarification_answers: Mapping[str, list[str]] | None = None,
        expected_intent_id: str | None = None,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
    ) -> dict[str, Any]:
        """One host-driven preparation entry; never authorizes or executes work.

        The host supplies semantic interpretation and branch selection. Existing
        intent/graph contracts and validators own their meaning. This returns a
        draft handoff, not an approved bundle or a second runtime state ledger.
        """
        permissions = dict.fromkeys((
            "data_download_allowed", "data_analysis_allowed", "model_training_allowed",
            "external_validation_allowed", "execution_authorized", "research_task_completed",
        ), False)
        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        result: dict[str, Any] = {
            "original_question": text, "dispatch": dispatch.to_dict(),
            "permissions": permissions, "branches": [], "clarifications": [],
            "missing_dependencies": [], "expected_outputs": [],
            "handoff_kind": "HOST_INTENT", "status": "HOST_INTENT_REQUIRED",
            "admission_policy": {
                "metadata_planning_requires_passport": False,
                "public_data_execution_requires_verified_passport": True,
                "passport_verified": False,
            },
        }
        if personal_clinical_wording(text):
            result.update(status="OUT_OF_SCOPE", handoff_kind="OUT_OF_SCOPE")
            return result
        if dispatch.status in {DispatchStatus.OUT_OF_SCOPE, DispatchStatus.NEEDS_CLARIFICATION}:
            result.update(status=dispatch.status.value, handoff_kind=(
                "OUT_OF_SCOPE" if dispatch.status is DispatchStatus.OUT_OF_SCOPE else "CLARIFICATION"
            ))
            if dispatch.clarification_question:
                result["clarifications"] = [{
                    "field": "scope", "question": dispatch.clarification_question,
                }]
            return result
        result["source_assessment_request"] = assessment_request(text)
        if source_assessment is None:
            result.update(status="HOST_ASSESSMENT_REQUIRED", handoff_kind="HOST_SCOPE_AND_PURPOSE")
            return result
        try:
            purpose = validate_assessment(source_assessment, text)
        except (ValueError, TypeError, ValidationError) as error:
            result.update(status="HOST_REPAIR", handoff_kind="HOST_REPAIR", repair_reason=str(error))
            return result
        result["requested_purpose"] = purpose
        if source_assessment["scope"] == "PERSONAL_CLINICAL":
            result.update(status="OUT_OF_SCOPE", handoff_kind="OUT_OF_SCOPE")
            return result
        if source_assessment["scope"] == "UNRESOLVED" or purpose == "UNRESOLVED":
            result.update(status="HOST_ASSESSMENT_REQUIRED", handoff_kind="HOST_SCOPE_AND_PURPOSE")
            return result
        if purpose in {"ANALYSIS", "MIXED"}:
            result["missing_dependencies"] = ["ANALYSIS_EXECUTION_CONTRACT_NOT_IMPLEMENTED",
                                              "VERIFIED_DATASET_PASSPORT_REQUIRED"]
        if research_intent is None:
            if selected_nodes is not None or clarification_answers is not None:
                raise ValueError("Host research_intent is required before selection or clarification")
            prepared = self.prepare_intent(text, input_mode=input_mode, context=context)
            result.update(
                candidate_intent=prepared["candidate_intent"],
                system_rules=prepared["system_rules"],
                instructions="Correct the candidate against the original question, then call "
                "research_task_intake again with the complete research_intent. "
                "Include the same source_assessment on each call. "
                "The candidate is heuristic, not validated semantic understanding. "
                "Preserve every requested purpose and output; do not substitute a literature "
                "review for cohort selection, analysis, or open-question planning. Distinguish "
                "human, animal and cell-line evidence, disease stage, treatment exposure and "
                "patient/sample/cell units. Unknown context is not automatically a question: "
                "keep feasibility unknowns explicit for resource discovery. Ask the researcher "
                "only for a consequential preference that cannot be inferred, an explicit "
                "request to be consulted, a change of direction, or an authorization boundary. "
                "Choose reversible methods yourself and record assumptions in intent notes. "
                "Do not invent endpoint, cohort availability, mechanism or data permission.",
            )
            return result

        intent = _IntakeIntentExtractor(_StaticIntentClient(research_intent)).extract(
            request, normalize_input(text), dispatch,
        )
        try:
            from pca_research_agent.decomposition.intake_grounding import endpoint_mismatch

            validate_subjects(intent, source_assessment, text)
            mismatch = endpoint_mismatch(intent.context.clinical_endpoint.values, text)
            if mismatch:
                raise ValueError(mismatch)
            if purpose in {"ANALYSIS", "MIXED"} and "analysis" not in intent.question_types:
                raise ValueError("Source requests analysis but intent drops analysis")
            if purpose == "LITERATURE" and "analysis" in intent.question_types:
                raise ValueError("Literature purpose conflicts with an analysis intent")
            if purpose == "COHORT_SELECTION" and not any(s.subject_type == "cohort" for s in intent.subjects):
                raise ValueError("Cohort-selection purpose conflicts with subject types")
            if missing_clarification_fields(intent, text):
                raise ValueError("Required clarification omitted: clinical_endpoint")
        except (ValueError, TypeError) as error:
            result.update(status="HOST_REPAIR", handoff_kind="HOST_REPAIR", repair_reason=str(error))
            return result
        if selected_nodes is not None:
            if clarification_answers is not None:
                raise ValueError("Clarify first, then select branches against the returned intent")
            if expected_intent_id != intent.intent_id:
                raise ValueError("Selection requires the exact expected_intent_id; copy validated_intent.intent_id "
                                 "from research_task_intake; stale or missing intent")
        if clarification_answers is not None:
            if expected_intent_id is None:
                raise ValueError("expected_intent_id is required for clarification")
            intent = apply_clarification(
                intent, clarification_answers, expected_intent_id=expected_intent_id,
            )
            intent = _IntakeIntentExtractor(_StaticIntentClient(intent.to_dict())).extract(
                request, normalize_input(text), dispatch,
            )
        result.update(
            validated_intent=intent.to_dict(), expected_outputs=list(intent.desired_outputs),
            execution_constraints=list(intent.constraints),
            domain_knowledge=knowledge_for_intent(intent),
            tool_selection={
                "next_tool": "select_research_tools",
                "instructions": "Use the validated intent and selected data to choose explicit "
                "task names and input type. Unknown tasks stay catalog gaps; never substitute "
                "the optional Cox verifier for primary analysis. Selection grants no execution.",
            },
            data_resources=resources_for_intent(
                intent, self._registry_path.parent / "datasets" if self._registry_path else None,
            ),
        )
        if intent.critical_ambiguities:
            result.update(
                status="NEEDS_CLARIFICATION", handoff_kind="CLARIFICATION",
                clarifications=[{"field": a.field, "question": a.question, "reason": a.reason}
                                for a in intent.critical_ambiguities],
            )
            return result
        if selected_nodes is None:
            candidates = ScientificDecomposer(
                intent_extractor=_IntakeIntentExtractor(_StaticIntentClient(intent.to_dict())),
                question_composer=_IntakeCandidateComposer(),
                registry_path=self._registry_path,
            ).decompose(request, dispatch)
            result.update(
                status="HOST_SELECTION_REQUIRED", handoff_kind="HOST_SELECTION",
                candidate_nodes=annotate_candidates(
                    candidates.to_dict()["nodes"], result["domain_knowledge"],
                ),
                instructions="Select relevant candidate node IDs and provide question, "
                "why_included and selection_reason. Call research_task_intake again with "
                "the validated_intent and selected_nodes. Pass its intent_id as "
                "expected_intent_id and keep source_assessment. Selection is a host task, "
                "not a new researcher approval. Use domain_knowledge and candidate "
                "domain_guidance_ids to avoid context/endpoint/model mismatches and "
                "explain the relevant choices. No execution is permitted.",
            )
            return result

        graph = ScientificDecomposer(
            intent_extractor=_IntakeIntentExtractor(_StaticIntentClient(intent.to_dict())),
            question_composer=StructuredQuestionGraphComposer(
                _StaticQuestionGraphClient(selected_nodes), candidate_composer=_IntakeCandidateComposer(),
            ),
            registry_path=self._registry_path,
        ).decompose(request, dispatch)
        result.update(question_graph=graph.to_dict(), branches=graph.to_dict()["nodes"])
        missing_fields = missing_clarification_fields(intent, text, graph.nodes)
        if missing_fields:
            result.update(status="HOST_REPAIR", handoff_kind="HOST_REPAIR",
                          repair_reason="Required clarification omitted: " + ", ".join(missing_fields))
            return result
        if graph.status.value == "INVALID":
            result.update(status="DECOMPOSITION_REPAIR", handoff_kind="HOST_REPAIR")
            return result
        kinds = {subject.subject_type for subject in intent.subjects}
        if "analysis" in intent.question_types:
            kind = "ANALYSIS_PLANNING"
            missing = ["ANALYSIS_EXECUTION_CONTRACT_NOT_IMPLEMENTED",
                       "VERIFIED_DATASET_PASSPORT_REQUIRED"]
        elif "cohort" in kinds:
            kind = "COHORT_PLANNING"
            missing = ["COHORT_EXECUTION_CONTRACT_NOT_IMPLEMENTED"]
        else:
            kind, missing = "RESEARCH_PLANNING", []
        classes = sorted({c for node in graph.nodes for c in node.candidate_capability_classes})
        result.update(
            status="HANDOFF_READY", handoff_kind=kind, missing_dependencies=missing,
            capability_requirements=[{
                "class_id": c,
                "implementation_status": self._capability_registry.get_class(c).implementation_status.value,
                "selection_status": "NOT_SELECTED_OR_AUTHORIZED",
            } for c in classes],
            next_action="Hand the candidate graph and unmet dependencies to task planning "
            "(roadmap section 6). Scientific checks still apply. Do not use the legacy "
            "literature task_boundary as an analysis/cohort authorization contract.",
        )
        return result

    def research_task_plan(
        self,
        text: str,
        task_id: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        source_assessment: Mapping[str, Any],
        expected_intent_id: str,
        *,
        scientific_review: Mapping[str, Any] | None = None,
        expected_graph_id: str | None = None,
        capability_selections: list[Mapping[str, Any]] | None = None,
        experimental_approvals: list[str] | None = None,
        save_checkpoint: bool = False,
        persist_plan: bool = False,
        expected_plan_id: str | None = None,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
    ) -> dict[str, Any]:
        """Continue the unified intake through native review/matching/plan preview.

        Revalidate source inputs, never trust a host-supplied handoff/graph. This
        continuation never grants execution authority. An explicit checkpoint
        saves only reviewed decomposition sources in the existing native store.
        """
        result = self.research_task_intake(
            text, research_intent, selected_nodes,
            source_assessment=source_assessment,
            expected_intent_id=expected_intent_id,
            input_mode=input_mode, context=context,
        )
        if result["status"] != "HANDOFF_READY":
            return result
        if not task_id.strip():
            raise ValueError("task_id must not be empty")
        graph = research_question_graph_from_payload(result["question_graph"])
        result["task_id"] = task_id
        if scientific_review is None:
            if capability_selections is not None:
                raise ValueError("Capability selection requires a source-bound scientific review")
            reviewer = ScientificReviewer()
            review = reviewer.review(graph)
            result["scientific_review"] = review.to_dict()
            if review.status is ScientificReviewStatus.PENDING_MODEL_REVIEW:
                result.update(
                    status="HOST_SCIENTIFIC_REVIEW_REQUIRED",
                    model_request=reviewer.build_model_request(graph),
                    next_action="Host supplies a scientific review with expected_graph_id; "
                    "no separate researcher approval or external model call is initiated.",
                )
            else:
                result.update(status="SCIENTIFIC_REVIEW_BLOCKED", next_action=review.next_stage)
            return result
        if expected_graph_id != graph.graph_id:
            raise ValueError("Scientific review requires the exact expected_graph_id; copy question_graph.graph_id "
                             "from research_task_plan")
        review = ScientificReviewer(_StaticScientificReviewClient(scientific_review)).review(graph)
        result["scientific_review"] = review.to_dict()
        if review.status is not ScientificReviewStatus.APPROVED:
            result.update(status="SCIENTIFIC_REVIEW_BLOCKED", next_action=review.next_stage)
            return result
        if save_checkpoint and not persist_plan:
            bundle = TaskDecompositionBundleStore(self._e2n_runs_root()).persist(
                task_id=task_id, intent=graph.intent, question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                allow_existing=True,
            )
            result["planning_checkpoint"] = {
                "decomposition_bundle_id": bundle.decomposition_bundle_id,
                "manifest_artifact": bundle.manifest_artifact,
                "source_attribution": "HOST_STRUCTURED_INPUT_NO_PROVIDER_RECEIPT",
                "execution_authorized": False,
            }
        retrieval = CapabilityRetriever(self._capability_registry).retrieve(graph, review)
        result["capability_retrieval"] = retrieval.to_dict()
        if capability_selections is None:
            result.update(
                status="HOST_CAPABILITY_SELECTION_REQUIRED" if any(
                    match.candidates for match in retrieval.node_matches
                ) else "CAPABILITY_GAP_RESOLUTION",
                next_action="Select exact applicable capabilities from these matches; "
                "uncovered questions remain gaps, not permission to change the research purpose.",
            )
            return result
        selections = tuple(
            CapabilitySelection(
                node_id=_required_mapping_string(item, "node_id"),
                capability_id=_required_mapping_string(item, "capability_id"),
                version=_required_mapping_string(item, "version"),
            ) for item in capability_selections
        )
        plan = ResearchPlanBuilder(self._capability_registry).build(
            task_id=task_id, graph=graph, review=review, selections=selections,
            experimental_approvals=tuple(experimental_approvals or ()),
        )
        runtime_gaps = []
        for node in plan.nodes:
            try:
                registration = self._workflow_registry.by_capability(
                    node.capability_id, node.capability_version,
                )
                if registration.adapter == node.adapter:
                    continue
                reason = "PLAN_RUNTIME_REGISTRATION_MISMATCH"
            except AnalysisWorkflowRegistryError:
                reason = "PLAN_RUNTIME_REGISTRATION_MISSING"
            runtime_gaps.append({"work_node_id": node.work_node_id, "reason": reason})
        # A native READY plan is only a compilation result, never an execution release.
        result.update(
            status="PLAN_PREVIEW_BLOCKED" if runtime_gaps or not plan.can_execute
            or result["missing_dependencies"] else "PLAN_PREVIEW_READY",
            plan_preview=plan.to_dict(), runtime_gaps=runtime_gaps,
            plan_persisted=False,
            next_action="Resolve listed coverage/runtime/contract dependencies before "
            "native task adoption. This preview is not an execution authorization.",
        )
        if persist_plan:
            if expected_plan_id != plan.plan_id:
                raise ValueError("Plan adoption requires the exact expected_plan_id; copy plan_preview.plan_id "
                                 "from research_task_plan")
            if result["status"] != "PLAN_PREVIEW_READY":
                result.update(status="PLAN_ADOPTION_BLOCKED", plan_persisted=False)
                return result
            # Native stores own all identities and persistence. No second task ledger.
            store = ResearchPlanStore(self._e2n_runs_root())
            with store.lineage_lock(task_id=task_id):
                existing = {p.plan_id: p for p in store.plans(task_id=task_id)}
                if plan.plan_id in existing:
                    if existing[plan.plan_id].to_dict() != plan.to_dict():
                        raise ValueError("Existing plan differs from source-bound candidate")
                    if store.is_superseded(task_id=task_id, plan_id=plan.plan_id):
                        raise ValueError("Cannot adopt a superseded plan")
                elif existing:
                    raise ValueError("Task already has a plan; use native replanning, not a new root")
                bundle = TaskDecompositionBundleStore(self._e2n_runs_root()).persist(
                    task_id=task_id, intent=graph.intent, question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    allow_existing=True,
                )
                if plan.plan_id not in existing:
                    store.persist(plan)
            result.update(
                status="PLAN_ADOPTED_NOT_AUTHORIZED", plan_persisted=True,
                planning_checkpoint={
                    "decomposition_bundle_id": bundle.decomposition_bundle_id,
                    "manifest_artifact": bundle.manifest_artifact,
                    "execution_authorized": False,
                },
                next_action="Inspect the native plan and its execution requirements with "
                "inspect_research_task_execution. Persistence grants no execution permission.",
            )
        return result

    def inspect_research_task_execution(
        self, task_id: str, plan_id: str, decomposition_bundle_id: str,
    ) -> dict[str, Any]:
        """Recover verified native state without executing or replaying finished work."""
        from pca_research_agent.planning.runtime import PlanExecutionStore

        sources = self.resume_research_task_planning(task_id, decomposition_bundle_id)
        store = ResearchPlanStore(self._e2n_runs_root())
        plan = store.load(task_id=task_id, plan_id=plan_id)
        from pca_research_agent.analysis.dataset_passport import verify_plan_source_binding

        try:
            verify_plan_source_binding(
                root=self._e2n_runs_root(), plan=plan,
                decomposition_bundle_id=decomposition_bundle_id,
                question_graph=sources["question_graph"],
                scientific_review=sources["scientific_review"],
                question_node_ids=tuple(n.question_node_id for n in plan.nodes),
            )
        except ValueError as error:
            raise ValueError(f"Plan does not match the exact reviewed source bundle: {error}") from error
        # Registries without native-admission recipes (e.g. legacy fakes) expose none.
        requires_admission = getattr(self._workflow_registry, "requires_native_admission", None)
        recipe_nodes = {n.work_node_id for n in plan.nodes
                        if requires_admission is not None
                        and requires_admission(n.capability_id, n.capability_version)}
        recipe_actions = {
            "READY": "EXECUTE_TASK_RECIPE_AFTER_ADMISSION",
            "REVIEW_REQUIRED": "SUMMARIZE_AND_REVIEW_RECIPE_RESULT",
        }
        execution = PlanExecutionStore(
            self._e2n_runs_root(), capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        with execution.read_locked_history(task_id=task_id, plan_id=plan_id) as snapshot:
            _, runtime, _ = snapshot
            successors = store.children(task_id=task_id, plan_id=plan_id)
            superseded = bool(successors)
        actions = {
            "READY": "TASK_EXECUTION_CONTRACT_REQUIRED",
            "WAITING_DEPENDENCIES": "WAIT_FOR_DEPENDENCIES",
            "RUNNING": "INSPECT_ATTEMPT_BEFORE_RECOVERY_NEVER_REEXECUTE",
            "REVIEW_REQUIRED": "NATIVE_ANALYSIS_REVIEW_REQUIRED",
            "FAILED_RETRYABLE": "NATIVE_RETRY_DECISION_REQUIRED",
            "REVISION_REQUIRED": "NATIVE_REPLAN_REQUIRED",
            "COMPLETED": "REUSE_VERIFIED_COMPLETION",
            "BLOCKED": "REPORT_BLOCKER",
            "BLOCKED_BY_DEPENDENCY": "REPORT_DEPENDENCY_BLOCKER",
        }
        return {
            "status": "SUPERSEDED_PLAN" if superseded else "EXECUTION_STATE_INSPECTED",
            "task_id": task_id, "plan_id": plan_id,
            "decomposition_bundle_id": decomposition_bundle_id,
            "successor_plans": [{"plan_id": p.plan_id, "graph_id": p.graph_id,
                                 "review_id": p.review_id} for p in successors],
            "runtime": runtime.to_dict(),
            "execution_constraints": sources["execution_constraints"],
            "nodes": [{"work_node_id": n.work_node_id, "status": n.status.value,
                       "next_action": "USE_SUCCESSOR_PLAN" if superseded else (
                           recipe_actions.get(n.status.value, actions[n.status.value])
                           if n.work_node_id in recipe_nodes else actions[n.status.value]),
                       "remaining_attempts": max(0, n.max_attempts - n.attempt_count),
                       "completion_artifact": n.completion_artifact.to_dict()
                       if n.completion_artifact else None} for n in runtime.nodes],
            "can_execute": False, "research_task_completed": False,
            "delivery_status": "TASK_REPORT_CONTRACT_REQUIRED",
            "instructions": "Native runtime completion is not task/report completion. "
            "Do not retry finished/running nodes or copy artifacts into a new task to reset "
            "attempt limits. Inspect existing scope and authorization before execution; "
            "missing analysis/cohort contracts and DatasetPassport cannot be replaced "
            "by legacy literature task_boundary or host assertions.",
        }

    def advance_research_plan_execution(
        self, task_id: str, plan_id: str, decomposition_bundle_id: str,
        action: str, *, expected_last_event_id: str | None,
        work_node_id: str | None = None,
        delivery_scope_contract_id: str | None = None,
        analysis_id: str | None = None,
    ) -> dict[str, Any]:
        """One source-bound native step; never a new authorization or retry ledger."""
        from pca_research_agent.decomposition.execution_constraints import (
            blocking_execution_constraints,
            capability_execution_scope,
        )
        from pca_research_agent.planning.executor import AnalysisPlanExecutor
        from pca_research_agent.planning.runtime import PlanExecutionStore
        from pca_research_agent.planning.scope_binding import load_approved_delivery_scope

        if action not in {"EXECUTE", "RECONCILE_REVIEW"}:
            raise ValueError("Supported actions are EXECUTE and RECONCILE_REVIEW")
        root = self._e2n_runs_root()
        plans = ResearchPlanStore(root)
        with plans.lineage_lock(task_id=task_id):
            observed = self.inspect_research_task_execution(task_id, plan_id, decomposition_bundle_id)
            if observed["status"] == "SUPERSEDED_PLAN":
                raise ValueError("Use the successor plan; the source plan is superseded")
            if observed["runtime"]["last_event_id"] != expected_last_event_id:
                raise ValueError("Stale execution snapshot; inspect before advancing")
            plan = plans.load(task_id=task_id, plan_id=plan_id)
            if not delivery_scope_contract_id:
                raise ValueError("An existing approved delivery-scope contract is required")
            # This is the native general delivery scope, never literature task_boundary.
            load_approved_delivery_scope(
                root, task_id=task_id, delivery_scope_contract_id=delivery_scope_contract_id,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
                _read_only_verification=True,
            )
            if action == "EXECUTE":
                if analysis_id is not None:
                    raise ValueError("Execution cannot supply an analysis result ID")
                matches = [n for n in plan.nodes if n.work_node_id == work_node_id]
                if len(matches) != 1:
                    raise ValueError("Select exactly one existing WorkNode")
                node = matches[0]
                current = next(n for n in observed["runtime"]["nodes"]
                               if n["work_node_id"] == work_node_id)
                if current["status"] != "READY":
                    raise ValueError("Only a READY node may execute; use native retry/replan review otherwise")
                descriptors = [d for d in self._capability_registry.capabilities()
                               if d.capability_id == node.capability_id
                               and d.version == node.capability_version]
                if len(descriptors) != 1:
                    raise ValueError("Exact capability descriptor is missing or duplicated")
                descriptor = descriptors[0]
                scope = capability_execution_scope(
                    capability_class=descriptor.capability_class,
                    network_required=descriptor.network_required,
                    resource_ids=descriptor.resource_ids,
                )
                blockers = blocking_execution_constraints(
                    observed["execution_constraints"],
                    is_data_analysis=scope.is_data_analysis,
                    requires_download=scope.requires_data_download,
                    uses_registered_dataset=scope.uses_registered_dataset,
                )
                if blockers:
                    return {**observed, "status": "EXECUTION_BLOCKED", "blockers": list(blockers)}
                AnalysisPlanExecutor(
                    workflow_registry=self._workflow_registry,
                    capability_registry=self._capability_registry,
                ).execute(runs_root=root, task_id=task_id, plan_id=plan_id,
                          work_node_id=work_node_id,
                          delivery_scope_contract_id=delivery_scope_contract_id)
            else:
                if not analysis_id or work_node_id is not None:
                    raise ValueError("Review reconciliation requires analysis_id only")
                PlanExecutionStore(
                    root, capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                ).reconcile_analysis_review(task_id=task_id, analysis_id=analysis_id,
                                            expected_plan_id=plan_id)
            return self.inspect_research_task_execution(task_id, plan_id, decomposition_bundle_id)

    def revise_unified_research_plan(
        self, task_id: str, source_plan_id: str, decomposition_bundle_id: str,
        planning_inputs: Mapping[str, Any], trigger: str, reason: str,
        *, expected_last_event_id: str | None,
        source_work_node_id: str | None = None,
        delivery_scope_contract_id: str | None = None,
    ) -> dict[str, Any]:
        """Revalidate a revised host plan, then use the native immutable replanner."""
        from pca_research_agent.planning.models import ReplanTrigger, ResearchPlanGraph
        from pca_research_agent.planning.replanner import ReplanRequest, ResearchPlanReplanner

        if (planning_inputs.get("task_id") != task_id
                or planning_inputs.get("persist_plan") or planning_inputs.get("save_checkpoint")):
            raise ValueError("Replanning requires same-task read-only planning inputs")
        # Re-run source, scope, graph, review and capability checks, not host plan JSON.
        candidate = self.research_task_plan(**dict(planning_inputs))
        if candidate["status"] != "PLAN_PREVIEW_READY":
            return {**candidate, "replan_persisted": False}
        plan = ResearchPlanGraph.from_dict(candidate["plan_preview"])
        root = self._e2n_runs_root()
        with ResearchPlanStore(root).lineage_lock(task_id=task_id):
            observed = self.inspect_research_task_execution(task_id, source_plan_id, decomposition_bundle_id)
            if observed["status"] == "SUPERSEDED_PLAN":
                raise ValueError("Cannot revise a superseded plan")
            if observed["runtime"]["last_event_id"] != expected_last_event_id:
                raise ValueError("Stale execution snapshot; inspect before replanning")
            if any(n["attempt_count"] and n["status"] != "COMPLETED"
                   for n in observed["runtime"]["nodes"]):
                raise ValueError("Unfinished attempts require the native reviewed retry/replan "
                                 "authorization path; do not reset attempts via a new plan")
            if (any(n["status"] == "COMPLETED" for n in observed["runtime"]["nodes"])
                    and delivery_scope_contract_id is None):
                raise ValueError("A completed source requires approved scope for native "
                                 "completion inheritance; do not drop reviewed results")
            graph = research_question_graph_from_payload(candidate["question_graph"])
            review = scientific_review_from_payload(candidate["scientific_review"])
            bundle = TaskDecompositionBundleStore(root).persist(
                task_id=task_id, intent=graph.intent, question_graph=graph,
                scientific_review=review, source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                allow_existing=True,
            )
            revision = ResearchPlanReplanner(root).revise(
                request=ReplanRequest(
                    task_id=task_id, source_plan_id=source_plan_id,
                    trigger=ReplanTrigger(trigger), reason=reason,
                    requested_by="HOST_REVIEWED_UNIFIED_PLAN",
                    source_work_node_id=source_work_node_id,
                    delivery_scope_contract_id=delivery_scope_contract_id,
                ), candidate_plan=plan,
            )
        return {"status": "REPLAN_PERSISTED_NOT_AUTHORIZED", "plan": revision.to_dict(),
                "decomposition_bundle_id": bundle.decomposition_bundle_id,
                "execution_authorized": False, "research_task_completed": False,
                "next_action": "Inspect this successor. Native lineage retains eligible reviewed "
                "completions; do not rerun completed work or reset failed-node attempt limits."}

    def research_plan_delivery_handoff(
        self, task_id: str, plan_id: str, decomposition_bundle_id: str,
    ) -> dict[str, Any]:
        """Deliver verified execution references/limitations, never fabricate a report."""
        observed = self.inspect_research_task_execution(task_id, plan_id, decomposition_bundle_id)
        completed = [n for n in observed["nodes"] if n["status"] == "COMPLETED"]
        remaining = [n for n in observed["nodes"] if n["status"] != "COMPLETED"]
        ready = (observed["status"] != "SUPERSEDED_PLAN" and bool(completed) and not remaining
                 and observed["runtime"]["status"] == "COMPLETED")
        return {
            "status": "EXECUTION_DELIVERY_HANDOFF" if ready else "INCOMPLETE_EXECUTION_HANDOFF",
            "task_id": task_id, "plan_id": plan_id,
            "decomposition_bundle_id": decomposition_bundle_id,
            "completed_artifacts": [n["completion_artifact"] for n in completed],
            "remaining_nodes": remaining, "execution_constraints": observed["execution_constraints"],
            "report_ready_from_execution": ready, "research_task_completed": False,
            "limitations": ["This is a source-linked execution handoff, not a scientific narrative.",
                            ("Task-wide coverage, claims and researcher-facing outputs need their "
                             "existing delivery/report checks (roadmap sections 8-9).")],
            "next_action": "Use existing task-completion/report tools for the agreed delivery scope; "
            "do not interpret node completion or missing dependencies as scientific success.",
        }

    def summarize_recipe_result(
        self, task_id: str, plan_id: str, work_node_id: str,
    ) -> dict[str, Any]:
        """Read verified kernel outputs without executing or approving the result."""
        from pca_research_agent.analysis.result_summary import summarize_recipe_result
        from pca_research_agent.planning.runtime import PlanExecutionStore

        runtime = PlanExecutionStore(
            self._e2n_runs_root(), capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        return summarize_recipe_result(
            self._e2n_runs_root(), runtime, task_id, plan_id, work_node_id,
        )

    def render_recipe_figures(
        self, task_id: str, plan_id: str, work_node_id: str,
    ) -> dict[str, Any]:
        """Render verified recipe artifacts without approving scientific results."""
        from pca_research_agent.analysis.recipe_figures import render_recipe_figures
        from pca_research_agent.planning.runtime import PlanExecutionStore

        runtime = PlanExecutionStore(
            self._e2n_runs_root(), capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        return render_recipe_figures(
            self._e2n_runs_root(), runtime, task_id, plan_id, work_node_id,
        )

    def render_recipe_report(
        self, task_id: str, plan_id: str, work_node_id: str,
    ) -> dict[str, Any]:
        """Render verified recipe artifacts without approving scientific results."""
        from pca_research_agent.analysis.recipe_report import render_recipe_report
        from pca_research_agent.planning.runtime import PlanExecutionStore

        runtime = PlanExecutionStore(
            self._e2n_runs_root(), capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        return render_recipe_report(
            self._e2n_runs_root(), runtime, task_id, plan_id, work_node_id,
        )

    def execute_task_recipe(
        self, task_id: str, plan_id: str, work_node_id: str,
        decomposition_bundle_id: str, method: str, parameters: dict,
        inputs: dict, statistical_unit: str,
    ) -> dict[str, Any]:
        """Execute a native recipe only after verified dataset admission."""
        from pca_research_agent.planning.executor import (
            AnalysisPlanExecutionError,
            AnalysisPlanExecutor,
        )

        try:
            manifest = AnalysisPlanExecutor().execute_recipe(
                runs_root=self._e2n_runs_root(), task_id=task_id, plan_id=plan_id,
                work_node_id=work_node_id, decomposition_bundle_id=decomposition_bundle_id,
                method=method, parameters=parameters, inputs=inputs,
                statistical_unit=statistical_unit,
            )
        except AnalysisPlanExecutionError as error:
            if error.code not in {
                "DATASET_ADMISSION_BLOCKED", "RECIPE_SOURCE_INVALID", "RECIPE_KERNEL_FAILED", "HOST_REPAIR",
            }:
                raise
            if error.code == "HOST_REPAIR":
                return {"status": "HOST_REPAIR", "handoff_kind": "HOST_REPAIR",
                        "repair_reason": str(error), "execution_authorized": False}
            return {
                "status": error.code, "message": str(error),
                "assessment": getattr(error, "assessment", None),
                "execution_authorized": False,
            }
        return {"status": "SCIENTIFIC_REVIEW_REQUIRED", "stage_manifest": manifest}

    def fetch_public_recipe_inputs(
        self, task_id: str, plan_id: str, work_node_id: str, dataset_id: str,
        method: str, parameters: dict,
    ) -> dict[str, Any]:
        """Fetch a pinned, use-matched public slice for one READY recipe node."""
        from pca_research_agent.analysis.public_fetch import fetch_public_recipe_inputs

        return fetch_public_recipe_inputs(
            runs_root=self._e2n_runs_root(), task_id=task_id, plan_id=plan_id,
            work_node_id=work_node_id, dataset_id=dataset_id, method=method, parameters=parameters,
        )

    def confirm_local_data_use(
        self, task_id: str, plan_id: str, work_node_id: str, inputs: dict,
        researcher_id: str, rights_to_use: bool, ethics_basis: str, deidentified: bool,
    ) -> dict[str, Any]:
        """Record researcher declarations against a reverified preparation record.

        `inputs` is the record returned by prepare_task_analysis_inputs, carrying
        recipe parameters and input roles. Confirmation grants no execution rights.
        """
        from pca_research_agent.analysis.local_admission import confirm_local_data_use

        return confirm_local_data_use(
            runs_root=self._e2n_runs_root(), task_id=task_id, plan_id=plan_id,
            work_node_id=work_node_id, inputs=inputs, researcher_id=researcher_id,
            rights_to_use=rights_to_use, ethics_basis=ethics_basis, deidentified=deidentified,
        )

    def prepare_task_analysis_inputs(
        self, task_id: str, decomposition_bundle_id: str, expected_graph_id: str,
        question_node_id: str, method: str, parameters: dict, inputs: dict,
    ) -> dict[str, Any]:
        """Prepare exact native-source/local-artifact linkage without execution."""
        from pca_research_agent.analysis.input_preparation import prepare_task_inputs

        return prepare_task_inputs(
            runs_root=self._e2n_runs_root(), task_id=task_id,
            decomposition_bundle_id=decomposition_bundle_id, expected_graph_id=expected_graph_id,
            question_node_id=question_node_id, method=method, parameters=parameters, inputs=inputs,
        )

    def resume_research_task_planning(
        self, task_id: str, decomposition_bundle_id: str,
    ) -> dict[str, Any]:
        """Read and verify native sources, then refresh matching without rerunning intake.

        This does not resume an execution attempt or reinterpret a saved scientific
        review as task authorization. Registry changes may alter available matches.
        """
        bundle = TaskDecompositionBundleStore(self._e2n_runs_root()).load(
            task_id=task_id, decomposition_bundle_id=decomposition_bundle_id,
        )
        graph = research_question_graph_from_payload(bundle.question_graph)
        review = scientific_review_from_payload(bundle.scientific_review)
        retrieval = CapabilityRetriever(self._capability_registry).retrieve(graph, review)
        return {
            "status": "PLANNING_CHECKPOINT_LOADED",
            "task_id": task_id, "decomposition_bundle_id": decomposition_bundle_id,
            "research_intent": graph.intent.to_dict(), "question_graph": graph.to_dict(),
            "scientific_review": review.to_dict(),
            "capability_retrieval": retrieval.to_dict(),
            "execution_constraints": list(graph.intent.constraints),
            "source_type": bundle.source_type.value,
            "provider_receipts_present": {
                "intent": bundle.research_intent_provider_call_receipt is not None,
                "graph": bundle.question_graph_provider_call_receipt is not None,
                "review": bundle.scientific_review_provider_call_receipt is not None,
            },
            "can_execute": False, "plan_persisted": False,
            "research_task_completed": False,
            "next_action": "Continue planning from these verified sources and current matches. "
            "The saved review is not an execution release or a replacement for source "
            "scope assessment, DatasetPassport, or a task execution contract.",
        }

    def prepare_intent(
        self,
        text: str,
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked

        candidate = ScientificDecomposer(registry_path=self._registry_path).decompose(
            request,
            dispatch,
        )
        result = {
            "status": "INTENT_REVIEW_REQUIRED",
            "dispatch": dispatch.to_dict(),
            "system_rules": RESEARCH_INTENT_SYSTEM_RULES,
            "candidate_intent": candidate.intent.to_dict(),
            "instructions": (
                "Review candidate_intent against the raw question. Preserve every "
                "context field, use UNRESOLVED instead of guessing, and then call "
                "get_question_candidates with the complete corrected intent object."
            ),
        }
        if host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(host_model_action_source_binding)
            self._host_model_action_request(
                host_model_action_source_binding,
                expected_action="DECOMPOSE",
            )
        return result

    def get_question_candidates(
        self,
        text: str,
        research_intent: Mapping[str, Any],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked

        intent_extractor = StructuredResearchIntentExtractor(_StaticIntentClient(research_intent))
        graph = ScientificDecomposer(
            intent_extractor=intent_extractor,
            question_composer=PlaybookQuestionComposer(),
            registry_path=self._registry_path,
        ).decompose(request, dispatch)
        result = {
            "status": "QUESTION_SELECTION_REQUIRED",
            "dispatch": dispatch.to_dict(),
            "validated_intent": graph.intent.to_dict(),
            "system_rules": SCIENTIFIC_DECOMPOSER_SYSTEM_RULES,
            "selected_playbooks": [
                {
                    "playbook_id": item.playbook_id,
                    "version": item.version,
                    "status": item.status,
                }
                for item in graph.selected_playbooks
            ],
            "candidate_nodes": [
                {
                    "node_id": node.node_id,
                    "axis": node.axis,
                    "question": node.question,
                    "why_included": node.why_included,
                    "priority": node.priority,
                    "dependencies": list(node.dependencies),
                    "evidence_needs": list(node.evidence_needs),
                    "pca_context_requirements": list(node.pca_context_requirements),
                    "allowed_claim_level": node.allowed_claim_level,
                }
                for node in graph.nodes
            ],
            "instructions": (
                "Select only relevant candidate node_id values. For every selected "
                "node provide node_id, a task-specific scientific question, "
                "why_included, and selection_reason. Then call "
                "finalize_scientific_decomposition with this exact validated_intent; "
                "all intent corrections must happen before this candidate step. "
                "Dependencies are added by code."
            ),
        }
        if host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(host_model_action_source_binding)
            host_request = self._host_model_action_request(
                host_model_action_source_binding,
                expected_action="DECOMPOSE",
            )
            result["host_stage_receipt_basis"] = {
                "stage_name": "Intent",
                "host_tool_name": "get_question_candidates",
                "host_bridge_contract_version": "m4e-0.1.0",
                "source_payload_sha256": host_request["context_payload_sha256"],
                "predecessor_result_sha256": None,
                "structured_result_sha256": _host_payload_sha256(result["validated_intent"]),
            }
        return result

    def finalize_decomposition(
        self,
        text: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked

        graph = self._build_question_graph(
            request,
            dispatch,
            research_intent,
            selected_nodes,
        )
        result = graph.to_dict()
        if host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(host_model_action_source_binding)
            self._host_model_action_request(
                host_model_action_source_binding,
                expected_action="DECOMPOSE",
            )
            intent_sha256 = _host_payload_sha256(graph.intent.to_dict())
            result["host_stage_receipt_basis"] = {
                "stage_name": "QuestionGraph",
                "host_tool_name": "finalize_scientific_decomposition",
                "host_bridge_contract_version": "m4e-0.1.0",
                "source_payload_sha256": _host_payload_sha256(
                    {
                        "research_intent": graph.intent.to_dict(),
                        "predecessor_result_sha256": intent_sha256,
                    }
                ),
                "predecessor_result_sha256": intent_sha256,
                "structured_result_sha256": _host_payload_sha256(graph.to_dict()),
            }
        return result

    def run_openai_decomposition_orchestration(
        self,
        text: str,
        task_id: str,
        *,
        attempt_label: str = "attempt-1",
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run or resume the bounded three-stage OpenAI decomposition chain."""

        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked
        try:
            config = OpenAIProviderConfig(
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
            orchestrator = OpenAIDecompositionOrchestrator(
                runs_root=self._e2n_runs_root(),
                registry_path=self._registry_path,
            )
            return orchestrator.run(
                request=request,
                dispatch=dispatch,
                task_id=task_id,
                attempt_label=attempt_label,
                config=config,
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
                "task_id": task_id,
                "error": str(error),
                "instructions": (
                    "No provider call was made; repair the provider configuration before retrying."
                ),
            }
        except (
            OpenAIDecompositionOrchestrationError,
            PlaybookRegistryError,
            ProviderCallStoreError,
            OSError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
                "task_id": task_id,
                "error": str(error),
                "instructions": (
                    "No unverified orchestration output may proceed; repair the "
                    "identity, Registry, or local Artifact state."
                ),
            }

    def run_openai_research_planning(
        self,
        text: str,
        task_id: str,
        *,
        attempt_label: str = "attempt-1",
        focused_plan_attempt_label: str | None = None,
        decomposition_bundle_id: str | None = None,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run or resume decomposition followed by independent focused review."""

        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return {
                **blocked,
                "can_enter_researcher_decision": False,
                "can_execute": False,
            }
        focused_label = (
            attempt_label if focused_plan_attempt_label is None else focused_plan_attempt_label
        )
        try:
            config = OpenAIProviderConfig(
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
            return OpenAIResearchPlanningOrchestrator(
                runs_root=self._e2n_runs_root(),
                registry_path=self._registry_path,
            ).run(
                request=request,
                dispatch=dispatch,
                task_id=task_id,
                decomposition_attempt_label=attempt_label,
                focused_plan_attempt_label=focused_label,
                config=config,
                decomposition_bundle_id=decomposition_bundle_id,
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_RESEARCH_PLANNING_PROVIDER_CONFIGURATION_ERROR",
                "task_id": task_id,
                "error": str(error),
                "can_enter_researcher_decision": False,
                "can_execute": False,
                "instructions": (
                    "No new Provider call was made; repair the Provider "
                    "configuration before retrying."
                ),
            }
        except (
            AnalysisWorkflowRegistryError,
            OpenAIDecompositionOrchestrationError,
            OpenAIFocusedPlanOrchestrationError,
            OpenAIResearchPlanningOrchestrationError,
            PlaybookRegistryError,
            ProviderCallStoreError,
            OSError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_RESEARCH_PLANNING_ARTIFACT_REJECTED",
                "task_id": task_id,
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "can_enter_researcher_decision": False,
                "can_execute": False,
                "instructions": (
                    "No unverified planning output may proceed; repair the exact "
                    "input, Registry, Runtime, or local Artifact state."
                ),
            }

    def run_openai_question_graph_composition(
        self,
        text: str,
        task_id: str,
        research_intent: Mapping[str, Any],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run one bounded OpenAI question selection over legal playbook nodes."""

        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked
        try:
            baseline = ScientificDecomposer(
                intent_extractor=StructuredResearchIntentExtractor(
                    _StaticIntentClient(research_intent)
                ),
                question_composer=PlaybookQuestionComposer(),
                registry_path=self._registry_path,
            ).decompose(request, dispatch)
        except (IntentExtractionError, PlaybookRegistryError) as error:
            return {
                "schema_version": "1.0.0",
                "status": "QUESTION_GRAPH_INPUT_REJECTED",
                "task_id": task_id,
                "error": str(error),
                "instructions": (
                    "No provider call was made; repair the ResearchIntent or "
                    "playbook registry before retrying."
                ),
            }
        if baseline.status.value != "CANDIDATE":
            return {
                "schema_version": "1.0.0",
                "status": "QUESTION_GRAPH_NOT_READY",
                "task_id": task_id,
                "research_question_graph": baseline.to_dict(),
                "instructions": (
                    "No provider call was made; resolve deterministic errors or "
                    "critical ambiguities before question selection."
                ),
            }
        try:
            provider_client = OpenAIQuestionGraphClient(
                task_id=task_id,
                runs_root=self._e2n_runs_root(),
                config=OpenAIProviderConfig(
                    model=model,
                    reasoning_effort=reasoning_effort,
                    timeout_seconds=timeout_seconds,
                    max_retries=max_retries,
                ),
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "QUESTION_GRAPH_PROVIDER_CONFIGURATION_ERROR",
                "task_id": task_id,
                "intent_id": baseline.intent.intent_id,
                "error": str(error),
                "instructions": (
                    "No provider call was made; repair the provider configuration before retrying."
                ),
            }
        model_request = question_graph_request_payload(
            baseline.intent.to_dict(),
            [asdict(node) for node in baseline.nodes],
        )
        try:
            candidate = provider_client.compose_question_graph(model_request)
        except OpenAIProviderCallError as error:
            receipt = provider_client.last_receipt
            return {
                "schema_version": "1.0.0",
                "status": "QUESTION_GRAPH_PROVIDER_CALL_FAILED",
                "task_id": task_id,
                "intent_id": baseline.intent.intent_id,
                "call_id": error.call_id,
                "receipt_path": error.receipt_path,
                "provider_call": receipt.to_dict() if receipt is not None else None,
                "error": str(error),
                "instructions": (
                    "Do not use a selection from this failed call; inspect the "
                    "receipt before deciding whether to retry."
                ),
            }
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "QUESTION_GRAPH_PROVIDER_CONFIGURATION_ERROR",
                "task_id": task_id,
                "intent_id": baseline.intent.intent_id,
                "error": str(error),
                "instructions": (
                    "No provider call was made; repair the stable composition "
                    "contract or provider configuration before retrying."
                ),
            }
        selected_nodes = candidate.get("selected_nodes")
        try:
            if not isinstance(selected_nodes, list):
                raise QuestionGraphCompositionError(
                    "Provider candidate does not contain selected_nodes"
                )
            graph = self._build_question_graph(
                request,
                dispatch,
                baseline.intent.to_dict(),
                selected_nodes,
            )
        except (
            IntentExtractionError,
            PlaybookRegistryError,
            QuestionGraphCompositionError,
        ) as error:
            receipt = provider_client.last_receipt
            if receipt is None:
                raise E2nHostBridgeError(
                    "QuestionGraph composition failed before a provider receipt was created"
                ) from error
            return {
                "schema_version": "1.0.0",
                "status": "QUESTION_GRAPH_CANDIDATE_REJECTED",
                "task_id": task_id,
                "intent_id": baseline.intent.intent_id,
                "provider_call": receipt.to_dict(),
                "error": str(error),
                "instructions": (
                    "Do not review or persist this rejected candidate; repair the "
                    "cause before a new provider call."
                ),
            }
        receipt = provider_client.last_receipt
        if receipt is None:
            raise E2nHostBridgeError("OpenAI QuestionGraph returned without a provider receipt")
        if graph.status.value != "CANDIDATE":
            return {
                "schema_version": "1.0.0",
                "status": "QUESTION_GRAPH_CANDIDATE_REJECTED",
                "task_id": task_id,
                "intent_id": graph.intent.intent_id,
                "graph_id": graph.graph_id,
                "provider_call": receipt.to_dict(),
                "selected_nodes": selected_nodes,
                "research_question_graph": graph.to_dict(),
                "instructions": (
                    "Do not review or persist this graph; resolve its deterministic "
                    "validation result before retrying."
                ),
            }
        return {
            "schema_version": "1.0.0",
            "status": "QUESTION_GRAPH_COMPLETED",
            "task_id": task_id,
            "intent_id": graph.intent.intent_id,
            "graph_id": graph.graph_id,
            "provider_call": receipt.to_dict(),
            "selected_nodes": selected_nodes,
            "research_question_graph": graph.to_dict(),
            "instructions": (
                "Run the independent ScientificReview on this exact graph. If it is "
                "approved, persist the exact graph provider call ID with the bundle."
            ),
        }

    def prepare_scientific_review(
        self,
        text: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked

        graph = self._build_question_graph(
            request,
            dispatch,
            research_intent,
            selected_nodes,
        )
        reviewer = ScientificReviewer()
        pending = reviewer.review(graph)
        if pending.status is not ScientificReviewStatus.PENDING_MODEL_REVIEW:
            return {
                "status": "SCIENTIFIC_REVIEW_NOT_READY",
                "research_question_graph": graph.to_dict(),
                "review": pending.to_dict(),
            }
        result = {
            "status": "SCIENTIFIC_REVIEW_REQUIRED",
            "research_question_graph": graph.to_dict(),
            "model_request": reviewer.build_model_request(graph),
            "instructions": (
                "Act only as the independent scientific reviewer. Review every "
                "required dimension and every node exactly once, then call "
                "finalize_scientific_review with the structured review object. "
                "Do not answer the scientific question."
            ),
        }
        if host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(host_model_action_source_binding)
            self._host_model_action_request(
                host_model_action_source_binding,
                expected_action="DECOMPOSE",
            )
        return result

    def run_openai_scientific_review(
        self,
        text: str,
        task_id: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run one explicit, tool-free OpenAI review and return its receipt."""

        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked
        try:
            graph = self._build_question_graph(
                request,
                dispatch,
                research_intent,
                selected_nodes,
            )
            deterministic_result = ScientificReviewer().review(graph)
            if deterministic_result.status is not ScientificReviewStatus.PENDING_MODEL_REVIEW:
                return {
                    "status": "SCIENTIFIC_REVIEW_NOT_READY",
                    "research_question_graph": graph.to_dict(),
                    "review": deterministic_result.to_dict(),
                }
        except (
            IntentExtractionError,
            PlaybookRegistryError,
            QuestionGraphCompositionError,
        ) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        try:
            provider_client = OpenAIScientificReviewClient(
                task_id=task_id,
                runs_root=self._e2n_runs_root(),
                config=OpenAIProviderConfig(
                    model=model,
                    reasoning_effort=reasoning_effort,
                    timeout_seconds=timeout_seconds,
                    max_retries=max_retries,
                ),
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "SCIENTIFIC_REVIEW_PROVIDER_CONFIGURATION_ERROR",
                "task_id": task_id,
                "graph_id": graph.graph_id,
                "error": str(error),
                "instructions": (
                    "No provider call was made; repair the provider configuration before retrying."
                ),
            }
        try:
            review = ScientificReviewer(provider_client).review(graph)
        except OpenAIProviderCallError as error:
            receipt = provider_client.last_receipt
            return {
                "schema_version": "1.0.0",
                "status": "SCIENTIFIC_REVIEW_PROVIDER_CALL_FAILED",
                "task_id": task_id,
                "graph_id": graph.graph_id,
                "call_id": error.call_id,
                "receipt_path": error.receipt_path,
                "provider_call": (receipt.to_dict() if receipt is not None else None),
                "error": str(error),
                "instructions": (
                    "Do not persist a review from this failed call; inspect the "
                    "receipt before deciding whether to retry."
                ),
            }
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "SCIENTIFIC_REVIEW_PROVIDER_CONFIGURATION_ERROR",
                "task_id": task_id,
                "graph_id": graph.graph_id,
                "error": str(error),
                "instructions": (
                    "No provider call was made; repair the stable reviewer contract "
                    "or provider configuration before retrying."
                ),
            }
        except ScientificReviewError as error:
            receipt = provider_client.last_receipt
            if receipt is None:
                raise E2nHostBridgeError(
                    "ScientificReview failed before a provider receipt was created"
                ) from error
            return {
                "schema_version": "1.0.0",
                "status": "SCIENTIFIC_REVIEW_REJECTED",
                "task_id": task_id,
                "graph_id": graph.graph_id,
                "provider_call": receipt.to_dict(),
                "error": str(error),
                "instructions": (
                    "Do not persist or use this rejected review candidate; inspect "
                    "the provider receipt and rerun only after repairing the cause."
                ),
            }
        receipt = provider_client.last_receipt
        if receipt is None:
            raise E2nHostBridgeError("OpenAI ScientificReview returned without a provider receipt")
        return {
            "schema_version": "1.0.0",
            "status": "SCIENTIFIC_REVIEW_COMPLETED",
            "task_id": task_id,
            "graph_id": graph.graph_id,
            "provider_call": receipt.to_dict(),
            "scientific_review": review.to_dict(),
            "instructions": (
                "Persist an APPROVED review with this exact provider call ID; "
                "REVISE or NEEDS_CLARIFICATION must return to its declared next stage."
            ),
        }

    def finalize_scientific_review(
        self,
        text: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        scientific_review: Mapping[str, Any],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked

        graph = self._build_question_graph(
            request,
            dispatch,
            research_intent,
            selected_nodes,
        )
        result = (
            ScientificReviewer(_StaticScientificReviewClient(scientific_review))
            .review(graph)
            .to_dict()
        )
        if host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(host_model_action_source_binding)
            self._host_model_action_request(
                host_model_action_source_binding,
                expected_action="DECOMPOSE",
            )
        return result

    def retrieve_capabilities(
        self,
        text: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        scientific_review: Mapping[str, Any],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
    ) -> dict[str, Any]:
        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked

        graph = self._build_question_graph(
            request,
            dispatch,
            research_intent,
            selected_nodes,
        )
        review = ScientificReviewer(_StaticScientificReviewClient(scientific_review)).review(graph)
        return CapabilityRetriever().retrieve(graph, review).to_dict()

    def build_research_plan(
        self,
        text: str,
        task_id: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        scientific_review: Mapping[str, Any],
        capability_selections: list[Mapping[str, Any]],
        experimental_approvals: list[str],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
    ) -> dict[str, Any]:
        """Persist only plans whose exact selections have Plan Runtime adapters.

        Registry-only selections return a read-only blocked preview plus the existing
        verified task frontier. They never create a plan directory.
        """

        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked

        graph = self._build_question_graph(
            request,
            dispatch,
            research_intent,
            selected_nodes,
        )
        review = ScientificReviewer(_StaticScientificReviewClient(scientific_review)).review(graph)
        selections = tuple(
            CapabilitySelection(
                node_id=_required_mapping_string(item, "node_id"),
                capability_id=_required_mapping_string(item, "capability_id"),
                version=_required_mapping_string(item, "version"),
            )
            for item in capability_selections
        )
        plan = ResearchPlanBuilder(self._capability_registry).build(
            task_id=task_id,
            graph=graph,
            review=review,
            selections=selections,
            experimental_approvals=tuple(experimental_approvals),
        )
        runtime_blocked_nodes = []
        for node in plan.nodes:
            try:
                registration = self._workflow_registry.by_capability(
                    node.capability_id,
                    node.capability_version,
                )
            except AnalysisWorkflowRegistryError:
                runtime_blocked_nodes.append((node, "PLAN_RUNTIME_REGISTRATION_MISSING"))
                continue
            if registration.adapter != node.adapter:
                runtime_blocked_nodes.append((node, "PLAN_RUNTIME_REGISTRATION_MISMATCH"))
        if runtime_blocked_nodes:
            runs_root = self._e2n_runs_root()
            try:
                verified_state = ResearchTaskCompletionStateResolver(
                    runs_root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                ).discover(task_id=task_id)
            except ResearchTaskCompletionStateError as error:
                raise TaskCompletionStateHostBridgeError(
                    _safe_task_completion_error_message(error, runs_root)
                ) from error
            except OSError as error:
                raise TaskCompletionStateHostBridgeError(
                    "ResearchTask current-state inventory could not be read"
                ) from error

            unregistered_keys = {
                (node.capability_id, node.capability_version) for node, _ in runtime_blocked_nodes
            }
            blocked_plan = replace(
                plan,
                status=PlanStatus.BLOCKED,
                next_stage="CAPABILITY_GAP_RESOLUTION",
                nodes=tuple(
                    replace(node, status=WorkNodeStatus.BLOCKED)
                    if (node.capability_id, node.capability_version) in unregistered_keys
                    else node
                    for node in plan.nodes
                ),
                warnings=tuple(
                    dict.fromkeys(
                        (
                            *plan.warnings,
                            *(
                                "Plan Runtime registration is absent for "
                                f"{node.capability_id}@{node.capability_version}; "
                                "Capability Registry presence alone does not authorize "
                                "WorkNode execution."
                                if runtime_status == "PLAN_RUNTIME_REGISTRATION_MISSING"
                                else "Plan Runtime registration does not match the "
                                "exact Capability adapter for "
                                f"{node.capability_id}@{node.capability_version}; "
                                "WorkNode execution is not authorized."
                                for node, runtime_status in runtime_blocked_nodes
                            ),
                        )
                    )
                ),
                can_execute=False,
            )
            blocked_plan_payload = blocked_plan.to_dict()
            _validate_research_plan_payload(blocked_plan_payload)
            runtime_statuses = {runtime_status for _, runtime_status in runtime_blocked_nodes}
            return {
                "status": "RESEARCH_PLAN_BLOCKED",
                "reason": (
                    next(iter(runtime_statuses))
                    if len(runtime_statuses) == 1
                    else "PLAN_RUNTIME_REGISTRATION_INVALID"
                ),
                "plan_persisted": False,
                "can_execute": False,
                "unregistered_capabilities": [
                    {
                        "question_node_id": node.question_node_id,
                        "capability_class": node.capability_class,
                        "capability_id": node.capability_id,
                        "capability_version": node.capability_version,
                        "runtime_status": runtime_status,
                    }
                    for node, runtime_status in runtime_blocked_nodes
                ],
                "verified_task_state": verified_state,
                "plan_preview": blocked_plan_payload,
                "instructions": (
                    "Do not persist or execute this preview. Use the exact verified "
                    "task state and next_action to continue the verified task "
                    "workflow; a Capability descriptor is not a Plan Runtime adapter."
                ),
            }

        persisted = ResearchPlanStore(self._e2n_runs_root()).persist(plan)
        return {
            "status": "RESEARCH_PLAN_PERSISTED",
            **persisted,
        }

    def persist_task_decomposition_bundle(
        self,
        text: str,
        task_id: str,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
        scientific_review: Mapping[str, Any],
        *,
        input_mode: str = "TEXT",
        context: str = "RESEARCH_SESSION",
        research_intent_provider_call_id: str | None = None,
        question_graph_provider_call_id: str | None = None,
        scientific_review_provider_call_id: str | None = None,
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist exact approved Intent/Graph/Review sources for E2n."""

        request = _request(text, input_mode, context)
        dispatch = self._dispatcher.dispatch(request)
        blocked = _blocked_result(dispatch)
        if blocked is not None:
            return blocked
        try:
            graph = self._build_question_graph(
                request,
                dispatch,
                research_intent,
                selected_nodes,
            )
            review = ScientificReviewer(_StaticScientificReviewClient(scientific_review)).review(
                graph
            )
            proposal_contract = _delivery_scope_proposal_contract(graph)
            bundle = TaskDecompositionBundleStore(self._e2n_runs_root()).persist(
                task_id=task_id,
                intent=graph.intent,
                question_graph=graph,
                scientific_review=review,
                source_type=(
                    DecompositionBundleSourceType.CODEX_HOST_HANDOFF
                    if host_model_action_source_binding is not None
                    else DecompositionBundleSourceType.LIVE_PIPELINE
                ),
                research_intent_provider_call_id=research_intent_provider_call_id,
                question_graph_provider_call_id=question_graph_provider_call_id,
                scientific_review_provider_call_id=(scientific_review_provider_call_id),
                host_model_action_source_binding=(host_model_action_source_binding),
            )
        except (
            IntentExtractionError,
            PlaybookRegistryError,
            QuestionGraphCompositionError,
            ScientificReviewError,
            TaskDecompositionBundleStoreError,
        ) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        result = {
            "status": "TASK_DECOMPOSITION_BUNDLE_PERSISTED",
            "task_id": bundle.task_id,
            "decomposition_bundle_id": bundle.decomposition_bundle_id,
            "source_type": bundle.source_type.value,
            "intent_id": bundle.intent["intent_id"],
            "graph_id": bundle.question_graph["graph_id"],
            "review_id": bundle.scientific_review["review_id"],
            "manifest_artifact": bundle.manifest_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "proposal_contract": proposal_contract,
            "instructions": (
                "Build and persist the exact reviewed ResearchPlanGraph, then call "
                "propose_initial_delivery_scope with this decomposition_bundle_id "
                "and a proposal that conforms to proposal_contract.json_schema."
            ),
        }
        if bundle.research_intent_provider_call_receipt is not None:
            result["research_intent_provider_call"] = bundle.manifest[
                "research_intent_provider_call"
            ]
        if bundle.question_graph_provider_call_receipt is not None:
            result["question_graph_provider_call"] = bundle.manifest["question_graph_provider_call"]
        if bundle.scientific_review_provider_call_receipt is not None:
            result["scientific_review_provider_call"] = bundle.manifest[
                "scientific_review_provider_call"
            ]
        if bundle.host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(
                bundle.host_model_action_source_binding
            )
            self._host_model_action_request(
                bundle.host_model_action_source_binding,
                expected_action="DECOMPOSE",
            )
            graph_sha256 = _host_payload_sha256(bundle.question_graph)
            result["host_stage_receipt_basis"] = {
                "stage_name": "ScientificReview",
                "host_tool_name": "persist_task_decomposition_bundle",
                "host_bridge_contract_version": "m4e-0.1.0",
                "source_payload_sha256": _host_payload_sha256(
                    {
                        "research_question_graph": bundle.question_graph,
                        "predecessor_result_sha256": graph_sha256,
                    }
                ),
                "predecessor_result_sha256": graph_sha256,
                "structured_result_sha256": bundle.artifact_index_artifact["sha256"],
            }
        return result

    def propose_focused_plan(
        self,
        task_id: str,
        decomposition_bundle_id: str,
        selections: list[Mapping[str, Any]],
        proposed_by: str,
        proposal_reason: str,
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build one exact focused candidate and its independent review packet."""

        try:
            compiler = FocusedPlanCompiler(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            source_graph, source_review = self._focused_sources(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
            )
            candidate = compiler.propose(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                source_graph=source_graph,
                source_review=source_review,
                selections=_focused_selections(selections),
                proposed_by=proposed_by,
                proposal_reason=proposal_reason,
                host_model_action_source_binding=(host_model_action_source_binding),
            )
            candidate_bundle = FocusedPlanEntryStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).persist_candidate(candidate)
            model_request = FocusedPlanReviewer.build_model_request(candidate)
        except (
            FocusedPlanError,
            FocusedPlanCompilationStoreError,
            TaskDecompositionBundleStoreError,
        ) as error:
            raise FocusedPlanHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        result = {
            "status": "FOCUSED_PLAN_SCIENTIFIC_REVIEW_REQUIRED",
            "task_id": task_id,
            "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
            "candidate_artifact": candidate_bundle.candidate_artifact,
            "candidate_index_artifact": (candidate_bundle.artifact_index_artifact),
            "model_request": model_request,
            "instructions": (
                "Review the complete focused graph and focus_provenance packet as an "
                "independent scientific reviewer. Do not hide any omitted node, "
                "Capability class, or dependency. Then call "
                "finalize_focused_plan_review with task_id, the persisted candidate "
                "ID, and structured scientific_review output."
            ),
        }
        if candidate.host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(
                candidate.host_model_action_source_binding
            )
            host_request = self._host_model_action_request(
                candidate.host_model_action_source_binding,
                expected_action="FOCUS_SELECT",
            )
            result["host_stage_receipt_basis"] = {
                "stage_name": "FocusedSelection",
                "host_tool_name": "propose_focused_plan",
                "host_bridge_contract_version": "m4e-0.1.0",
                "source_payload_sha256": host_request["context_payload_sha256"],
                "predecessor_result_sha256": None,
                "structured_result_sha256": candidate_bundle.candidate_artifact["sha256"],
            }
        return result

    def run_openai_focused_plan_proposal(
        self,
        task_id: str,
        decomposition_bundle_id: str,
        *,
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Select, verify, and persist one limited focus with one Provider call."""

        try:
            source_graph, source_review = self._focused_sources(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
            )
            capability_registry = self._capability_registry
            workflow_registry = self._workflow_registry
            retrieval = CapabilityRetriever(capability_registry).retrieve(
                source_graph,
                source_review,
            )
            runtime_eligible = focused_plan_runtime_eligible_selections(
                retrieval,
                workflow_registry,
                research_intent=source_graph.intent,
                capability_registry=capability_registry,
            )
            execution_constraints = focused_plan_runtime_blocking_execution_constraints(
                retrieval,
                source_graph.intent,
                workflow_registry,
                capability_registry=capability_registry,
            )
        except (
            AnalysisWorkflowRegistryError,
            CapabilityRegistryError,
            FocusedPlanError,
            TaskDecompositionBundleStoreError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_ARTIFACT_REJECTED",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "No Provider call was made. Repair or recover the exact approved "
                    "decomposition bundle before retrying."
                ),
            }
        if not runtime_eligible:
            result = {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_NOT_READY",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "source_retrieval_id": retrieval.retrieval_id,
                "capability_retrieval": retrieval.to_dict(),
                "instructions": (
                    "No exact applicable executable Capability is available. Do not "
                    "pay for a selection call or invent an implementation."
                ),
            }
            if execution_constraints:
                result.update(
                    {
                        "disposition": "REVIEW_REQUIRED",
                        "execution_constraints": list(execution_constraints),
                        "instructions": (
                            execution_constraint_block_message(execution_constraints) + " "
                            "Do not call a selection Provider or create a focused candidate."
                        ),
                    }
                )
                if requires_dataset_passport_verification(execution_constraints):
                    result["dataset_audit_verification_status"] = "NOT_IMPLEMENTED"
            return result
        try:
            config = OpenAIProviderConfig(
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
            provider_client = OpenAIFocusedPlanSelectionClient(
                task_id=task_id,
                runs_root=self._e2n_runs_root(),
                config=config,
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_CONFIGURATION_ERROR",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "error": str(error),
                "instructions": (
                    "No Provider call was made; repair the Provider configuration before retrying."
                ),
            }
        request = focused_plan_selection_request_payload(
            source_graph.to_dict(),
            source_review.to_dict(),
            retrieval.to_dict(),
            runtime_eligible,
        )
        try:
            output = provider_client.select_focused_plan(request)
        except OpenAIProviderCallError as error:
            receipt = provider_client.last_receipt
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_PROVIDER_CALL_FAILED",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "call_id": error.call_id,
                "receipt_path": error.receipt_path,
                "provider_call": (receipt.to_dict() if receipt is not None else None),
                "error": str(error),
                "instructions": (
                    "Do not use a selection from this failed call; inspect the "
                    "receipt before deciding whether to retry."
                ),
            }
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_CONFIGURATION_ERROR",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "error": str(error),
                "instructions": (
                    "No usable Provider candidate was created; repair the stable "
                    "selection contract before retrying."
                ),
            }
        receipt = provider_client.last_receipt
        if receipt is None:
            raise FocusedPlanHostBridgeError(
                "OpenAI focused selection returned without a Provider receipt"
            )
        try:
            candidate = FocusedPlanCompiler(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).propose(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                source_graph=source_graph,
                source_review=source_review,
                selections=_focused_selections(output.get("selections")),
                proposed_by=f"OpenAI:{config.model}",
                proposal_reason=_focused_required_string(
                    output,
                    "proposal_reason",
                ),
                proposal_provider_call_id=receipt.call_id,
            )
            candidate_bundle = FocusedPlanEntryStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).persist_candidate(candidate)
            model_request = FocusedPlanReviewer.build_model_request(candidate)
        except FocusedPlanError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_CANDIDATE_REJECTED",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "provider_call": receipt.to_dict(),
                "error": str(error),
                "instructions": (
                    "Do not review or persist this rejected focus; all omissions remain unfinished."
                ),
            }
        except FocusedPlanCompilationStoreError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_ARTIFACT_REJECTED",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "provider_call": receipt.to_dict(),
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "The verified selection could not be stored safely; do not "
                    "reconstruct or review an unpersisted candidate."
                ),
            }
        return {
            "schema_version": "1.0.0",
            "status": "OPENAI_FOCUSED_PLAN_PROPOSAL_COMPLETED",
            "task_id": task_id,
            "decomposition_bundle_id": decomposition_bundle_id,
            "source_retrieval_id": retrieval.retrieval_id,
            "provider_call": receipt.to_dict(),
            "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
            "candidate_artifact": candidate_bundle.candidate_artifact,
            "candidate_index_artifact": candidate_bundle.artifact_index_artifact,
            "model_request": model_request,
            "instructions": (
                "Give the complete graph-plus-omission model_request to an "
                "independent scientific reviewer. This Provider-selected focus is "
                "not approved and does not authorize execution."
            ),
        }

    def run_openai_focused_plan_orchestration(
        self,
        task_id: str,
        decomposition_bundle_id: str,
        *,
        attempt_label: str = "attempt-1",
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run or resume bounded focused selection and independent review."""

        try:
            config = OpenAIProviderConfig(
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
            return OpenAIFocusedPlanOrchestrator(
                runs_root=self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).run(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                attempt_label=attempt_label,
                config=config,
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CONFIGURATION_ERROR",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "error": str(error),
                "instructions": (
                    "No Provider call was made; repair the Provider configuration before retrying."
                ),
            }
        except (
            AnalysisWorkflowRegistryError,
            OpenAIDecompositionOrchestrationError,
            OpenAIFocusedPlanOrchestrationError,
            ProviderCallStoreError,
            OSError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "No unverified focused orchestration output may proceed; repair "
                    "the exact source, Registry, or local Artifact state."
                ),
            }

    def run_openai_replan_recommendation(
        self,
        task_id: str,
        source_plan_id: str,
        trigger: str,
        reason: str,
        *,
        source_work_node_id: str | None = None,
        attempt_label: str = "attempt-1",
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run or resume one read-only route recommendation for replanning."""

        try:
            replan_trigger = ReplanTrigger(trigger)
            config = OpenAIProviderConfig(
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
            return OpenAIReplanRecommendationOrchestrator(
                runs_root=self._e2n_runs_root(),
            ).run(
                task_id=task_id,
                source_plan_id=source_plan_id,
                trigger=replan_trigger,
                reason=reason,
                source_work_node_id=source_work_node_id,
                attempt_label=attempt_label,
                config=config,
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_REPLAN_RECOMMENDATION_CONFIGURATION_ERROR",
                "task_id": task_id,
                "source_plan_id": source_plan_id,
                **replan_denied_authority(),
                "error": str(error),
                "instructions": (
                    "No Provider call was made; repair the Provider configuration before retrying."
                ),
            }
        except (ValueError, ReplanRecommendationNotReadyError) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_REPLAN_RECOMMENDATION_NOT_READY",
                "task_id": task_id,
                "source_plan_id": source_plan_id,
                **replan_denied_authority(),
                "error": str(error),
                "instructions": (
                    "No Provider call was made. Supply a trigger that matches the "
                    "integrity-checked source plan and runtime state."
                ),
            }
        except (
            OpenAIReplanRecommendationError,
            ProviderCallStoreError,
            OSError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_REPLAN_RECOMMENDATION_ARTIFACT_REJECTED",
                "task_id": task_id,
                "source_plan_id": source_plan_id,
                **replan_denied_authority(),
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "No unverified recommendation may proceed; repair the exact "
                    "source plan, event history, or Provider Artifact state."
                ),
            }

    def prepare_replan_candidate_authoring(
        self,
        task_id: str,
        recommendation_call_id: str,
        source_focused_plan_compilation_id: str,
    ) -> dict[str, Any]:
        """Persist one read-only, provenance-complete authoring readiness packet."""

        try:
            runs_root = self._e2n_runs_root()
            packet = ReplanAuthoringReadinessPacketBuilder(
                runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).build(
                task_id=task_id,
                recommendation_call_id=recommendation_call_id,
                source_focused_plan_compilation_id=(source_focused_plan_compilation_id),
            )
            store = ReplanAuthoringReadinessStore(
                runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            bundle = store.persist(packet)
            bundle = store.verify_current(bundle)
        except (ReplanAuthoringReadinessError, ValueError, OSError) as error:
            return {
                "schema_version": "1.0.0",
                "status": "REPLAN_AUTHORING_READINESS_REJECTED",
                "task_id": task_id,
                "recommendation_call_id": recommendation_call_id,
                "source_focused_plan_compilation_id": (source_focused_plan_compilation_id),
                **replan_denied_authority(),
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "Do not author or mutate a plan. Repair or refresh the exact "
                    "recommendation, focused compilation, source plan, event head, "
                    "or Registry provenance before retrying."
                ),
            }
        return {
            "schema_version": "1.0.0",
            "status": "REPLAN_AUTHORING_READINESS_READY",
            "task_id": task_id,
            "replan_authoring_readiness_id": (bundle.replan_authoring_readiness_id),
            "recommendation_call_id": recommendation_call_id,
            "source_plan_id": packet["source_plan_id"],
            "source_last_event_id": packet["source_last_event_id"],
            "source_focused_plan_compilation_id": (source_focused_plan_compilation_id),
            "supported_change_domain": packet["supported_change_domain"],
            "runtime_eligible_selections": packet["runtime_eligible_selections"],
            **replan_denied_authority(),
            "current_sources_verified": True,
            "readiness_packet_artifact": bundle.packet_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "next_stage": "BOUNDED_REPLAN_CANDIDATE_AUTHORING",
            "instructions": (
                "This immutable packet only proves that bounded Capability "
                "reselection inputs are complete. It does not author a candidate, "
                "approve a successor, change delivery scope, or authorize execution."
            ),
        }

    def propose_replan_candidate(
        self,
        task_id: str,
        replan_authoring_readiness_id: str,
        selections: Sequence[Mapping[str, Any]],
        authored_by: str,
        proposal_reason: str,
    ) -> dict[str, Any]:
        """Compile and persist one bounded, non-authoritative plan candidate."""

        try:
            runs_root = self._e2n_runs_root()
            candidate = ReplanCandidateCompiler(runs_root).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(replan_authoring_readiness_id),
                selections=replan_selections_from_payload(selections),
                authored_by=authored_by,
                proposal_reason=proposal_reason,
            )
            store = ReplanCandidateStore(runs_root)
            bundle = store.verify_current(store.persist(candidate))
        except (
            FocusedPlanCompilationStoreError,
            ReplanCandidateError,
            ValueError,
            OSError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "REPLAN_CANDIDATE_REJECTED",
                "task_id": task_id,
                "replan_authoring_readiness_id": (replan_authoring_readiness_id),
                **replan_denied_authority(),
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "No candidate or successor was authorized. Use exactly one "
                    "readiness-listed Capability choice for every source node/class, "
                    "change at least one exact version, and refresh stale sources."
                ),
            }
        candidate_payload = candidate.to_dict()
        return {
            "schema_version": "1.0.0",
            "status": "REPLAN_CANDIDATE_PERSISTED",
            "task_id": task_id,
            "replan_candidate_id": bundle.replan_candidate_id,
            "replan_authoring_readiness_id": (candidate.replan_authoring_readiness_id),
            "source_plan_id": candidate.source_plan_id,
            "source_last_event_id": candidate.source_last_event_id,
            "supported_change_domain": candidate.supported_change_domain,
            "selection_decisions": [asdict(item) for item in candidate.selection_decisions],
            "change_summary": candidate_payload["change_summary"],
            "requested_experimental_approvals": list(candidate.requested_experimental_approvals),
            "candidate_plan_status": candidate.fresh_candidate_plan.status.value,
            "candidate_plan_internal_can_execute": (candidate.fresh_candidate_plan.can_execute),
            **replan_denied_authority(),
            "current_sources_verified": True,
            "candidate_artifact": bundle.candidate_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "next_stage": "REPLAN_INDEPENDENT_REVIEW",
            "instructions": (
                "This is an immutable candidate for independent review. Its nested "
                "fresh plan is not current and grants no successor, Capability "
                "approval, delivery-scope, execution, or completion authority."
            ),
        }

    def prepare_replan_review(
        self,
        task_id: str,
        replan_candidate_id: str,
    ) -> dict[str, Any]:
        """Return the exact, read-only packet for an independent reviewer."""

        try:
            packet = ReplanReviewPacketBuilder(self._e2n_runs_root()).build(
                task_id=task_id,
                replan_candidate_id=replan_candidate_id,
            )
        except (ReplanCandidateError, ReplanReviewError, ValueError, OSError) as error:
            return {
                "schema_version": "1.0.0",
                "status": "REPLAN_REVIEW_PACKET_REJECTED",
                "task_id": task_id,
                "replan_candidate_id": replan_candidate_id,
                **replan_denied_authority(),
                "error": _safe_task_completion_error_message(error, self._e2n_runs_root()),
                "instructions": (
                    "Do not review, authorize, or execute this candidate. Repair or "
                    "refresh its exact immutable sources before retrying."
                ),
            }
        return {
            "schema_version": "1.0.0",
            "status": "REPLAN_REVIEW_PACKET_READY",
            "task_id": task_id,
            "replan_candidate_id": replan_candidate_id,
            "replan_review_packet_id": packet["replan_review_packet_id"],
            "review_packet": packet,
            **replan_denied_authority(),
            "current_sources_verified": True,
            "next_stage": "REPLAN_INDEPENDENT_REVIEW_SUBMISSION",
            "instructions": (
                "Give this entire packet to an independent reviewer. The reviewer "
                "must assess all eight dimensions and cannot grant experimental "
                "approval, create a successor, change scope, execute, or complete."
            ),
        }

    def submit_replan_review(
        self,
        task_id: str,
        replan_candidate_id: str,
        review_submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate and persist an independent review without authorizing a plan."""

        try:
            runs_root = self._e2n_runs_root()
            packet = ReplanReviewPacketBuilder(runs_root).build(
                task_id=task_id,
                replan_candidate_id=replan_candidate_id,
            )
            review = replan_review_from_payload(packet=packet, payload=review_submission)
            store = ReplanReviewStore(runs_root)
            bundle = store.verify_current(store.persist(packet=packet, review=review))
        except (ReplanCandidateError, ReplanReviewError, ValueError, OSError) as error:
            return {
                "schema_version": "1.0.0",
                "status": "REPLAN_REVIEW_REJECTED",
                "task_id": task_id,
                "replan_candidate_id": replan_candidate_id,
                **replan_denied_authority(),
                "error": _safe_task_completion_error_message(error, self._e2n_runs_root()),
                "instructions": (
                    "No review, successor, approval, or execution authority was "
                    "accepted. Use an independent reviewer, all fixed dimensions, "
                    "and a verdict-consistent structured submission."
                ),
            }
        return {
            "schema_version": "1.0.0",
            "status": review.status,
            "task_id": task_id,
            "replan_candidate_id": replan_candidate_id,
            "replan_review_id": bundle.replan_review_id,
            "replan_review_packet_id": review.replan_review_packet_id,
            "overall_verdict": review.overall_verdict,
            "requested_experimental_approvals": list(review.requested_experimental_approvals),
            **replan_denied_authority(),
            "current_sources_verified": True,
            "review_artifact": bundle.review_artifact,
            "review_packet_artifact": bundle.packet_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "next_stage": review.next_stage,
            "instructions": (
                "This review is immutable and non-authoritative. APPROVE only opens "
                "a separate researcher-decision stage; it does not create a successor "
                "or approve experimental Capabilities."
            ),
        }

    def confirm_replan_researcher_decision(
        self,
        task_id: str,
        replan_review_id: str,
        decision_submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist one final researcher decision without creating a successor."""

        try:
            runs_root = self._e2n_runs_root()
            review_store = ReplanReviewStore(runs_root)
            review_bundle = review_store.verify_current(
                review_store.load(
                    task_id=task_id,
                    replan_review_id=replan_review_id,
                )
            )
            decision = replan_researcher_decision_from_payload(
                review_bundle=review_bundle,
                payload=decision_submission,
            )
            store = ReplanResearcherDecisionStore(runs_root)
            bundle = store.verify_current(
                store.persist(
                    review_bundle=review_bundle,
                    decision=decision,
                )
            )
        except (
            ReplanResearcherDecisionError,
            ReplanReviewError,
            ValueError,
            OSError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "REPLAN_RESEARCHER_DECISION_REJECTED",
                "task_id": task_id,
                "replan_review_id": replan_review_id,
                **replan_denied_authority(),
                "error": _safe_task_completion_error_message(error, self._e2n_runs_root()),
                "instructions": (
                    "No decision, Capability approval, successor, scope change, "
                    "execution, or completion authority was accepted. Use the exact "
                    "approved review, an independent researcher identity, and the "
                    "complete structured attestations."
                ),
            }
        return {
            "schema_version": "1.0.0",
            "status": decision.status,
            "task_id": task_id,
            "replan_candidate_id": decision.replan_candidate_id,
            "replan_review_id": replan_review_id,
            "replan_researcher_decision_id": (bundle.replan_researcher_decision_id),
            "action": decision.action,
            "approved_experimental_capabilities": list(decision.approved_experimental_capabilities),
            **replan_denied_authority(),
            "current_sources_verified": True,
            "decision_artifact": bundle.decision_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "next_stage": decision.next_stage,
            "instructions": (
                "This immutable researcher decision records consent only. Even an "
                "approval cannot create a successor or make the nested candidate "
                "current. A separate Replanner validation and unique-successor gate "
                "is still required."
            ),
        }

    def authorize_replan_successor(
        self,
        task_id: str,
        replan_candidate_id: str,
        replan_researcher_decision_id: str,
    ) -> dict[str, Any]:
        """Revalidate the complete gate and persist or recover one successor."""

        try:
            result = ReplanSuccessorAuthorizer(self._e2n_runs_root()).authorize(
                task_id=task_id,
                replan_candidate_id=replan_candidate_id,
                replan_researcher_decision_id=(replan_researcher_decision_id),
            )
        except (
            ReplanSuccessorAuthorizationError,
            ValueError,
            OSError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "REPLAN_SUCCESSOR_AUTHORIZATION_REJECTED",
                "task_id": task_id,
                "replan_candidate_id": replan_candidate_id,
                "replan_researcher_decision_id": (replan_researcher_decision_id),
                **replan_denied_authority(),
                "error": _safe_task_completion_error_message(error, self._e2n_runs_root()),
                "instructions": (
                    "No successor or execution authority was granted. Repair the "
                    "exact candidate, independent review, researcher decision, "
                    "source event head, Registry, workflow, or Artifact integrity."
                ),
            }
        plan = result.plan
        authorization = result.replan_authorization
        return {
            "schema_version": "1.0.0",
            "status": "REPLAN_SUCCESSOR_AUTHORIZED",
            "task_id": task_id,
            "source_plan_id": plan.parent_plan_id,
            "plan_id": plan.plan_id,
            "plan_version": plan.plan_version,
            "plan_series_id": plan.plan_series_id,
            "replan_candidate_id": authorization["replan_candidate_id"],
            "replan_review_id": authorization["replan_review_id"],
            "replan_researcher_decision_id": authorization["replan_researcher_decision_id"],
            "replan_authorization_id": authorization["replan_authorization_id"],
            "approved_experimental_capabilities": authorization[
                "approved_experimental_capabilities"
            ],
            "recovered_existing_successor": (result.recovered_existing_successor),
            **replan_denied_authority(),
            "can_execute": True,
            "authorization_verified": True,
            "plan_artifact": result.plan_artifact,
            "next_stage": "EXECUTION",
            "instructions": (
                "Execute only this exact persisted plan ID through the normal Plan "
                "Runtime. This authorization does not permit another successor, a "
                "delivery-scope change, or ResearchTask completion."
            ),
        }

    def finalize_focused_plan_review(
        self,
        task_id: str,
        focused_plan_candidate_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Bind one structured second review to an exact focused candidate."""

        try:
            entry_store = FocusedPlanEntryStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            candidate_bundle = entry_store.load_candidate(
                task_id=task_id,
                focused_plan_candidate_id=focused_plan_candidate_id,
            )
            candidate = candidate_bundle.candidate
            receipt = FocusedPlanReviewer(_StaticScientificReviewClient(scientific_review)).review(
                candidate
            )
        except (
            FocusedPlanError,
            FocusedPlanCompilationStoreError,
            TaskDecompositionBundleStoreError,
        ) as error:
            raise FocusedPlanHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        approved = (
            receipt.scientific_review.status is ScientificReviewStatus.APPROVED
            and receipt.scientific_review.can_proceed_to_capability_retrieval
        )
        required_experimental = sorted(
            f"{item.capability_id}@{item.version}"
            for item in candidate.selections
            if item.maturity == "EXPERIMENTAL"
        )
        try:
            review_bundle = (
                entry_store.persist_review(
                    candidate=candidate,
                    review_receipt=receipt,
                )
                if approved
                else None
            )
        except FocusedPlanCompilationStoreError as error:
            raise FocusedPlanHostBridgeError(
                _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                )
            ) from error
        result = {
            "status": (
                "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
                if approved
                else "FOCUSED_PLAN_REVISION_REQUIRED"
            ),
            "task_id": task_id,
            "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
            "focused_plan_review_receipt_id": (
                receipt.focused_plan_review_receipt_id if approved else None
            ),
            "review_receipt_artifact": (
                review_bundle.review_receipt_artifact if review_bundle is not None else None
            ),
            "review_index_artifact": (
                review_bundle.artifact_index_artifact if review_bundle is not None else None
            ),
            "scientific_review": receipt.scientific_review.to_dict(),
            "researcher_decision_contract": (
                {
                    "action": (FocusedExecutionDecisionAction.APPROVE_FOCUSED_EXECUTION.value),
                    "required_true_attestations": [
                        "reviewed_all_node_exclusions",
                        "reviewed_all_capability_class_gaps",
                        "reviewed_all_dependency_omissions",
                        "confirms_full_scope_claim_false",
                        "confirms_omitted_scope_remains_uncompleted",
                    ],
                    "required_experimental_capabilities": required_experimental,
                }
                if approved
                else None
            ),
            "instructions": (
                "An independent researcher may approve only after inspecting the "
                "candidate, review receipt, every omission, and every required "
                "experimental Capability approval."
                if approved
                else "The focused scientific review did not approve execution. Revise "
                "the focus; do not call confirm_focused_plan_decision."
            ),
        }
        if candidate.host_model_action_source_binding is not None:
            result["host_model_action_source_binding"] = dict(
                candidate.host_model_action_source_binding
            )
            self._host_model_action_request(
                candidate.host_model_action_source_binding,
                expected_action="FOCUS_SELECT",
            )
            if review_bundle is not None:
                result["host_stage_receipt_basis"] = {
                    "stage_name": "FocusedScientificReview",
                    "host_tool_name": "finalize_focused_plan_review",
                    "host_bridge_contract_version": "m4e-0.1.0",
                    "source_payload_sha256": _host_payload_sha256(candidate.review_context()),
                    "predecessor_result_sha256": (candidate_bundle.candidate_artifact["sha256"]),
                    "structured_result_sha256": (review_bundle.artifact_index_artifact["sha256"]),
                }
        return result

    def run_openai_focused_plan_review(
        self,
        task_id: str,
        focused_plan_candidate_id: str,
        *,
        model: str = "gpt-5.6-sol",
        reasoning_effort: str = "medium",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        """Run one non-recoverable review call; prefer the focused orchestrator."""

        try:
            entry_store = FocusedPlanEntryStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            candidate_bundle = entry_store.load_candidate(
                task_id=task_id,
                focused_plan_candidate_id=focused_plan_candidate_id,
            )
            candidate = candidate_bundle.candidate
        except (
            FocusedPlanCompilationStoreError,
            TaskDecompositionBundleStoreError,
        ) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_REVIEW_ARTIFACT_REJECTED",
                "task_id": task_id,
                "focused_plan_candidate_id": focused_plan_candidate_id,
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "No Provider call was made. Recover and verify the exact "
                    "persisted focused candidate before retrying."
                ),
            }
        try:
            config = OpenAIProviderConfig(
                model=model,
                reasoning_effort=reasoning_effort,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
            provider_client = OpenAIFocusedPlanReviewClient(
                task_id=task_id,
                runs_root=self._e2n_runs_root(),
                config=config,
            )
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_REVIEW_CONFIGURATION_ERROR",
                "task_id": task_id,
                "focused_plan_candidate_id": focused_plan_candidate_id,
                "error": str(error),
                "instructions": (
                    "No Provider call was made; repair the Provider configuration before retrying."
                ),
            }
        try:
            model_request = FocusedPlanReviewer.build_model_request(candidate)
            output = provider_client.review_question_graph(model_request)
        except OpenAIProviderCallError as error:
            receipt = provider_client.last_receipt
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_REVIEW_PROVIDER_CALL_FAILED",
                "task_id": task_id,
                "focused_plan_candidate_id": focused_plan_candidate_id,
                "call_id": error.call_id,
                "receipt_path": error.receipt_path,
                "provider_call": (receipt.to_dict() if receipt is not None else None),
                "error": str(error),
                "instructions": (
                    "Do not use a review from this failed call; inspect the receipt "
                    "before deciding whether to retry."
                ),
            }
        except OpenAIProviderConfigurationError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_REVIEW_CONFIGURATION_ERROR",
                "task_id": task_id,
                "focused_plan_candidate_id": focused_plan_candidate_id,
                "error": str(error),
                "instructions": (
                    "No usable review was created; repair the stable focused-review "
                    "contract before retrying."
                ),
            }
        except (FocusedPlanError, TypeError, ValueError) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_REVIEW_ARTIFACT_REJECTED",
                "task_id": task_id,
                "focused_plan_candidate_id": focused_plan_candidate_id,
                "provider_call": None,
                "error": str(error),
                "instructions": (
                    "No Provider call was made; the persisted candidate could not "
                    "produce a trustworthy independent-review packet."
                ),
            }
        provider_receipt = provider_client.last_receipt
        if provider_receipt is None:
            raise FocusedPlanHostBridgeError(
                "OpenAI focused review returned without a Provider receipt"
            )
        try:
            review_receipt = FocusedPlanReviewer(_StaticScientificReviewClient(output)).review(
                candidate,
                review_provider_call_id=provider_receipt.call_id,
            )
            approved = (
                review_receipt.scientific_review.status is ScientificReviewStatus.APPROVED
                and review_receipt.scientific_review.can_proceed_to_capability_retrieval
            )
            review_bundle = (
                entry_store.persist_review(
                    candidate=candidate,
                    review_receipt=review_receipt,
                )
                if approved
                else None
            )
        except (FocusedPlanError, TypeError, ValueError) as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_REVIEW_CANDIDATE_REJECTED",
                "task_id": task_id,
                "focused_plan_candidate_id": focused_plan_candidate_id,
                "provider_call": provider_receipt.to_dict(),
                "error": str(error),
                "instructions": (
                    "Do not persist or use the rejected review; the focused plan "
                    "remains unapproved."
                ),
            }
        except FocusedPlanCompilationStoreError as error:
            return {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_REVIEW_ARTIFACT_REJECTED",
                "task_id": task_id,
                "focused_plan_candidate_id": focused_plan_candidate_id,
                "provider_call": provider_receipt.to_dict(),
                "error": _safe_task_completion_error_message(
                    error,
                    self._e2n_runs_root(),
                ),
                "instructions": (
                    "The verified review could not be stored safely; do not infer "
                    "that researcher approval is open."
                ),
            }
        required_experimental = sorted(
            f"{item.capability_id}@{item.version}"
            for item in candidate.selections
            if item.maturity == "EXPERIMENTAL"
        )
        return {
            "schema_version": "1.0.0",
            "status": (
                "OPENAI_FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
                if approved
                else "OPENAI_FOCUSED_PLAN_REVISION_REQUIRED"
            ),
            "task_id": task_id,
            "focused_plan_candidate_id": focused_plan_candidate_id,
            "provider_call": provider_receipt.to_dict(),
            "focused_plan_review_receipt_id": (
                review_receipt.focused_plan_review_receipt_id if approved else None
            ),
            "review_receipt_artifact": (
                review_bundle.review_receipt_artifact if review_bundle is not None else None
            ),
            "review_index_artifact": (
                review_bundle.artifact_index_artifact if review_bundle is not None else None
            ),
            "scientific_review": review_receipt.scientific_review.to_dict(),
            "researcher_decision_contract": (
                {
                    "action": (FocusedExecutionDecisionAction.APPROVE_FOCUSED_EXECUTION.value),
                    "required_true_attestations": [
                        "reviewed_all_node_exclusions",
                        "reviewed_all_capability_class_gaps",
                        "reviewed_all_dependency_omissions",
                        "confirms_full_scope_claim_false",
                        "confirms_omitted_scope_remains_uncompleted",
                    ],
                    "required_experimental_capabilities": required_experimental,
                }
                if approved
                else None
            ),
            "instructions": (
                "An independent researcher must still inspect every omission and "
                "experimental approval before confirming focused execution. This "
                "lower-level call is not retry-safe after a lost response; prefer "
                "run_openai_focused_plan_orchestration."
                if approved
                else "The independent review did not approve this focus. Revise the "
                "focus and do not request a researcher execution decision."
            ),
        }

    def confirm_focused_plan_decision(
        self,
        task_id: str,
        focused_plan_candidate_id: str,
        focused_plan_review_receipt_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Finalize, persist, and current-verify one approved focused compilation."""

        try:
            entry_store = FocusedPlanEntryStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            candidate_bundle = entry_store.load_candidate(
                task_id=task_id,
                focused_plan_candidate_id=focused_plan_candidate_id,
            )
            review_bundle = entry_store.load_review(
                task_id=task_id,
                focused_plan_candidate_id=focused_plan_candidate_id,
                focused_plan_review_receipt_id=(focused_plan_review_receipt_id),
            )
            result = FocusedPlanCompiler(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).finalize(
                candidate=candidate_bundle.candidate,
                review_receipt=review_bundle.review_receipt,
                **_focused_researcher_decision(researcher_decision),
            )
            store = FocusedPlanCompilationStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            bundle = store.persist(result)
            verified = store.verify_current(bundle)
        except (
            FocusedPlanError,
            FocusedPlanCompilationStoreError,
            TaskDecompositionBundleStoreError,
        ) as error:
            raise FocusedPlanHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        return _focused_compilation_response(
            verified,
            status="FOCUSED_PLAN_COMPILATION_PERSISTED",
        )

    def get_focused_plan_compilation(
        self,
        task_id: str,
        focused_plan_candidate_id: str,
    ) -> dict[str, Any]:
        """Recover one current-verified compilation after a lost decision response."""

        try:
            store = FocusedPlanCompilationStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            bundle = store.find_by_candidate(
                task_id=task_id,
                focused_plan_candidate_id=focused_plan_candidate_id,
            )
            if bundle is None:
                return {
                    "status": "FOCUSED_PLAN_COMPILATION_NOT_FOUND",
                    "task_id": task_id,
                    "focused_plan_candidate_id": focused_plan_candidate_id,
                    "instructions": (
                        "No compilation is persisted for this candidate. Do not infer "
                        "that a previous researcher decision succeeded."
                    ),
                }
            verified = store.verify_current(bundle)
        except FocusedPlanCompilationStoreError as error:
            raise FocusedPlanHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        return _focused_compilation_response(
            verified,
            status="FOCUSED_PLAN_COMPILATION_RECOVERED",
        )

    def propose_initial_delivery_scope(
        self,
        task_id: str,
        decomposition_bundle_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Compile and persist one immutable PROPOSED initial E2n contract."""

        try:
            contract = DeliveryScopeContractCompiler(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).compile_initial(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                proposal=proposal,
            )
            bundle = DeliveryScopeContractStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).persist(
                contract=contract,
            )
        except (DeliveryScopeContractError, DeliveryScopeContractStoreError) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        return {
            "status": "DELIVERY_SCOPE_CONTRACT_PERSISTED",
            "task_id": bundle.task_id,
            "delivery_scope_contract_id": bundle.delivery_scope_contract_id,
            "contract": bundle.contract,
            "contract_artifact": bundle.contract_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "instructions": (
                "The contract remains PROPOSED. Call "
                "prepare_delivery_scope_approval before any E2o use."
            ),
        }

    def prepare_focused_delivery_scope(
        self,
        task_id: str,
        focused_plan_compilation_id: str,
    ) -> dict[str, Any]:
        """Prepare restricted E2n authoring from one exact focused compilation."""

        try:
            return FocusedDeliveryScopeAdapter(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).prepare(
                task_id=task_id,
                focused_plan_compilation_id=focused_plan_compilation_id,
            )
        except FocusedDeliveryScopeAdapterError as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error

    def propose_focused_delivery_scope(
        self,
        task_id: str,
        focused_plan_compilation_id: str,
        authoring: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist one full-scope E2n proposal bound to a focused root plan."""

        try:
            contract = FocusedDeliveryScopeAdapter(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).compile_contract(
                task_id=task_id,
                focused_plan_compilation_id=focused_plan_compilation_id,
                authoring=authoring,
            )
            bundle = DeliveryScopeContractStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).persist(
                contract=contract,
            )
        except (
            DeliveryScopeContractStoreError,
            FocusedDeliveryScopeAdapterError,
        ) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        return {
            "status": "FOCUSED_DELIVERY_SCOPE_CONTRACT_PERSISTED",
            "task_id": bundle.task_id,
            "focused_plan_compilation_id": focused_plan_compilation_id,
            "delivery_scope_contract_id": bundle.delivery_scope_contract_id,
            "contract": bundle.contract,
            "contract_artifact": bundle.contract_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "instructions": (
                "The focused-root contract remains PROPOSED and still represents "
                "the complete reviewed ResearchTask scope. Call "
                "prepare_delivery_scope_approval before any E2o use."
            ),
        }

    def propose_delivery_scope_successor(
        self,
        task_id: str,
        parent_delivery_scope_contract_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Compile and persist one immutable N+1 E2n contract proposal."""

        try:
            contract = DeliveryScopeContractVersionCompiler(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).compile_change(
                task_id=task_id,
                parent_delivery_scope_contract_id=parent_delivery_scope_contract_id,
                proposal=proposal,
            )
            bundle = DeliveryScopeContractStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).persist(
                contract=contract,
            )
        except (
            DeliveryScopeContractVersionError,
            DeliveryScopeContractStoreError,
        ) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        return {
            "status": "DELIVERY_SCOPE_SUCCESSOR_PERSISTED",
            "task_id": bundle.task_id,
            "delivery_scope_contract_id": bundle.delivery_scope_contract_id,
            "delivery_scope_version": bundle.contract["delivery_scope_version"],
            "parent_delivery_scope_contract_id": bundle.contract[
                "parent_delivery_scope_contract_id"
            ],
            "change_classification": bundle.contract["change_classification"],
            "post_execution_scope_change": bundle.contract["post_execution_scope_change"],
            "contract": bundle.contract,
            "contract_artifact": bundle.contract_artifact,
            "artifact_index_artifact": bundle.artifact_index_artifact,
            "instructions": (
                "The successor remains PROPOSED and does not inherit parent approval. "
                "A parent may have at most one successor. Call "
                "prepare_delivery_scope_approval for this exact contract ID."
            ),
        }

    def get_delivery_scope_successor(
        self,
        task_id: str,
        parent_delivery_scope_contract_id: str,
    ) -> dict[str, Any]:
        """Recover the unique persisted successor identity for one exact parent."""

        try:
            bundle = DeliveryScopeContractStore(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).successor_for_parent(
                task_id=task_id,
                parent_delivery_scope_contract_id=parent_delivery_scope_contract_id,
            )
        except DeliveryScopeContractStoreError as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error
        if bundle is None:
            return {
                "status": "NO_DELIVERY_SCOPE_SUCCESSOR",
                "task_id": task_id,
                "parent_delivery_scope_contract_id": (parent_delivery_scope_contract_id),
                "successor": None,
                "instructions": (
                    "No successor is persisted for this parent. A new successor "
                    "proposal may be submitted."
                ),
            }
        return {
            "status": "DELIVERY_SCOPE_SUCCESSOR_FOUND",
            "task_id": bundle.task_id,
            "parent_delivery_scope_contract_id": (parent_delivery_scope_contract_id),
            "successor": {
                "delivery_scope_contract_id": bundle.delivery_scope_contract_id,
                "delivery_scope_version": bundle.contract["delivery_scope_version"],
                "contract_status": bundle.contract["status"],
                "change_classification": bundle.contract["change_classification"],
                "post_execution_scope_change": bundle.contract["post_execution_scope_change"],
                "contract_artifact": bundle.contract_artifact,
                "artifact_index_artifact": bundle.artifact_index_artifact,
            },
            "instructions": (
                "Reuse this successor ID and do not propose another child for the "
                "same parent. Call prepare_delivery_scope_approval to recover or "
                "continue its independent approval workflow."
            ),
        }

    def prepare_delivery_scope_approval(
        self,
        task_id: str,
        delivery_scope_contract_id: str,
    ) -> dict[str, Any]:
        """Prepare deterministic E2n checks and an independent-review packet."""

        try:
            return DeliveryScopeApprovalWorkflow(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).prepare(
                task_id=task_id,
                delivery_scope_contract_id=delivery_scope_contract_id,
            )
        except (DeliveryScopeApprovalError, RunEventError) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error

    def finalize_delivery_scope_review(
        self,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record one independent E2n delivery-scope review."""

        try:
            return DeliveryScopeApprovalWorkflow(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=scientific_review,
            )
        except (DeliveryScopeApprovalError, RunEventError) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error

    def confirm_delivery_scope_decision(
        self,
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record the researcher E2n decision without mutating the proposal."""

        try:
            return DeliveryScopeApprovalWorkflow(
                self._e2n_runs_root(),
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).confirm_researcher_decision(
                task_id=task_id,
                workflow_id=workflow_id,
                researcher_decision=researcher_decision,
            )
        except (DeliveryScopeApprovalError, RunEventError) as error:
            raise E2nHostBridgeError(
                _safe_task_completion_error_message(error, self._e2n_runs_root())
            ) from error

    def get_research_task_completion_state(
        self,
        task_id: str,
    ) -> dict[str, Any]:
        """Discover the exact verified E2c0 or E2n-E2q frontier read-only."""

        runs_root = self._e2n_runs_root()
        try:
            return ResearchTaskCompletionStateResolver(
                runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).discover(task_id=task_id)
        except ResearchTaskCompletionStateError as error:
            raise TaskCompletionStateHostBridgeError(
                _safe_task_completion_error_message(error, runs_root)
            ) from error
        except OSError as error:
            raise TaskCompletionStateHostBridgeError(
                "ResearchTask current-state inventory could not be read"
            ) from error

    def capture_execution_coverage_epoch(
        self,
        task_id: str,
        delivery_scope_contract_id: str,
        e2m_workflow_id: str | None = None,
        e2m_assembly_id: str | None = None,
    ) -> dict[str, Any]:
        """Freeze and immediately reverify one immutable E2o source epoch."""

        runs_root = self._e2n_runs_root()
        captured = None
        try:
            captured = ExecutionCoverageEpochCapture(runs_root).capture(
                task_id=task_id,
                delivery_scope_contract_id=delivery_scope_contract_id,
                e2m_workflow_id=e2m_workflow_id,
                e2m_assembly_id=e2m_assembly_id,
            )
            verified = ExecutionCoverageEpochStore(runs_root).verify_current(
                task_id=task_id,
                coverage_epoch_id=captured.coverage_epoch_id,
            )
        except ExecutionCoverageEpochError as error:
            recovery_identity = (
                f" Persisted coverage_epoch_id={captured.coverage_epoch_id}."
                if captured is not None
                else ""
            )
            raise E2oHostBridgeError(
                _safe_task_completion_error_message(error, runs_root) + recovery_identity
            ) from error

        epoch = verified.epoch
        return {
            "status": "EXECUTION_COVERAGE_EPOCH_CAPTURED",
            "task_id": epoch["task_id"],
            "coverage_epoch_id": epoch["coverage_epoch_id"],
            "delivery_scope_contract_id": epoch["delivery_scope_contract_id"],
            "delivery_scope_version": epoch["delivery_scope_version"],
            "plan_series_id": epoch["plan_series_id"],
            "root_plan_id": epoch["root_plan_id"],
            "head_plan_id": epoch["head_plan_id"],
            "head_plan_version": epoch["head_plan_version"],
            "head_delivery_scope_alignment": epoch["head_delivery_scope_alignment"],
            "claim_ledger_snapshot_id": epoch["claim_ledger_snapshot_id"],
            "claim_ledger_version": epoch["claim_ledger_version"],
            "e2m_source": _e2m_source_summary(epoch["e2m_source"]),
            "e2m_matches_captured_ledger": epoch["e2m_matches_captured_ledger"],
            "current_verification": "VERIFIED",
            "permissions": epoch["permissions"],
            "epoch_artifact": verified.epoch_artifact,
            "artifact_index_artifact": verified.artifact_index_artifact,
            "instructions": (
                "This immutable epoch only freezes the exact current sources for "
                "E2o coverage adjudication. It does not prove delivery coverage, "
                "authorize report writing, complete the ResearchTask, validate a "
                "hypothesis, or authorize causal or clinical claims. If "
                "e2m_matches_captured_ledger is false, downstream stages treat "
                "that E2m report as stale and ignore it; assemble a matching E2m "
                "terminal and recapture the epoch."
            ),
        }

    def adjudicate_execution_coverage(
        self,
        task_id: str,
        coverage_epoch_id: str,
    ) -> dict[str, Any]:
        """Build one immutable E2o matrix from one current source epoch."""

        runs_root = self._e2n_runs_root()
        try:
            verified = ExecutionCoverageAdjudicator(runs_root).adjudicate(
                task_id=task_id,
                coverage_epoch_id=coverage_epoch_id,
            )
        except (
            ExecutionCoverageAdjudicationError,
            ExecutionCoverageEpochError,
        ) as error:
            raise E2oHostBridgeError(
                _safe_task_completion_error_message(error, runs_root)
            ) from error
        except OSError as error:
            raise E2oHostBridgeError(
                "Coverage adjudication could not persist its immutable bundle"
            ) from error

        matrix = verified.matrix
        return {
            "status": "EXECUTION_COVERAGE_ADJUDICATED",
            "task_id": matrix["task_id"],
            "coverage_matrix_id": matrix["coverage_matrix_id"],
            "coverage_epoch_id": matrix["coverage_epoch_id"],
            "delivery_scope_contract_id": matrix["delivery_scope_contract_id"],
            "delivery_scope_version": matrix["delivery_scope_version"],
            "head_plan_id": matrix["head_plan_id"],
            "head_plan_version": matrix["head_plan_version"],
            "coverage_status": matrix["status"],
            "summary": matrix["summary"],
            "scope_adjudications": [
                {
                    "scope_item_id": row["scope_item_id"],
                    "question_node_id": row["question_node_id"],
                    "required_for_completion": row["required_for_completion"],
                    "judgement": row["judgement"],
                    "reason_codes": row["reason_codes"],
                    "next_actions": row["next_actions"],
                    "work_node_count": len(row["work_node_evidence"]),
                    "matched_record_count": len(
                        {
                            record_id
                            for binding in row["record_binding_assessments"]
                            for record_id in binding["linked_record_ids"]
                        }
                    ),
                }
                for row in matrix["scope_rows"]
            ],
            "delivery_adjudications": [
                {
                    "delivery_item_id": row["delivery_item_id"],
                    "delivery_key": row["delivery_key"],
                    "delivery_type": row["delivery_type"],
                    "required_for_completion": row["required_for_completion"],
                    "judgement": row["judgement"],
                    "reason_codes": row["reason_codes"],
                    "next_actions": row["next_actions"],
                }
                for row in matrix["delivery_rows"]
            ],
            "gaps": matrix["gaps"],
            "scope_record_link_count": len(verified.scope_record_links),
            "evaluated_at_utc": matrix["evaluated_at_utc"],
            "current_verification": "VERIFIED",
            "permissions": matrix["permissions"],
            "matrix_artifact": verified.matrix_artifact,
            "artifact_index_artifact": verified.artifact_index_artifact,
            "instructions": (
                "Use coverage_status, gaps, and the compact scope and delivery "
                "adjudications to choose the next governed step. READY_FOR_COMPLETE_"
                "REPORT_WRITING or READY_FOR_PARTIAL_REPORT_WRITING only establishes "
                "eligibility for the matching E2p path. Call capture_research_task_"
                "report_writing_inputs with this exact matrix ID; do not invent a "
                "writing packet or report identity. "
                "REPLAN_REQUIRED or BLOCKED must not be overridden; resolve the "
                "recorded next_actions or create and independently approve an E2n "
                "successor, then capture a new epoch and adjudicate again. The full "
                "matrix and ScopeRecordLinks remain in the immutable Artifact Index; "
                "do not reconstruct them from this compact response. This matrix does "
                "not complete the ResearchTask, validate a hypothesis, or authorize "
                "causal or clinical claims. If any source may have drifted, capture "
                "a new epoch and re-adjudicate before downstream use. Retrying this "
                "tool with the same exact current epoch recovers the existing matrix "
                "identity instead of creating a second matrix."
            ),
        }

    def capture_research_task_report_writing_inputs(
        self,
        task_id: str,
        coverage_matrix_id: str,
    ) -> dict[str, Any]:
        """Freeze and reverify one scope-filtered E2p writing packet."""

        runs_root = self._e2n_runs_root()
        captured = None
        try:
            captured = ResearchTaskReportWritingInputCapture(runs_root).capture(
                task_id=task_id,
                coverage_matrix_id=coverage_matrix_id,
            )
            verified = ResearchTaskReportWritingInputStore(runs_root).verify_current(
                task_id=task_id,
                report_writing_packet_id=captured.report_writing_packet_id,
            )
            report_contract = _research_task_report_contract()
        except ResearchTaskReportWritingInputError as error:
            recovery_identity = (
                f" Persisted report_writing_packet_id={captured.report_writing_packet_id}."
                if captured is not None
                else ""
            )
            raise E2pHostBridgeError(
                _safe_task_completion_error_message(error, runs_root) + recovery_identity
            ) from error
        except OSError as error:
            recovery_identity = (
                f" Persisted report_writing_packet_id={captured.report_writing_packet_id}."
                if captured is not None
                else ""
            )
            raise E2pHostBridgeError(
                "E2p writing-input capture could not persist its immutable bundle"
                + recovery_identity
            ) from error

        packet = verified.packet
        return {
            "status": "RESEARCH_TASK_REPORT_WRITING_INPUTS_CAPTURED",
            "task_id": packet["task_id"],
            "report_writing_packet_id": packet["report_writing_packet_id"],
            "coverage_matrix_id": packet["coverage_matrix_id"],
            "coverage_epoch_id": packet["coverage_epoch_id"],
            "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
            "writing_mode": packet["writing_mode"],
            "writing_mode_reason_codes": packet["writing_mode_reason_codes"],
            "e2m_source_status": packet["e2m_source_status"],
            "coverage_gaps": packet["coverage_gaps"],
            "required_coverage_gaps": packet["required_coverage_gaps"],
            "source_counts": {
                "scope_sources": len(packet["scope_source_catalog"]),
                "claim_records": len(packet["claim_record_catalog"]),
                "content_units": len(packet["content_unit_catalog"]),
                "citations": len(packet["citation_catalog"]),
                "source_artifacts": len(packet["source_artifact_catalog"]),
            },
            "current_verification": "VERIFIED",
            "permissions": packet["permissions"],
            "writing_packet": packet,
            "report_contract": report_contract,
            "packet_artifact": verified.packet_artifact,
            "artifact_index_artifact": verified.artifact_index_artifact,
            "instructions": (
                "Author only from writing_packet. Follow report_contract.json_schema "
                "and its authoring instructions. report_id may be omitted because "
                "submit_research_task_report_proposal computes it deterministically; "
                "if supplied, it must exactly match. This packet permits only its "
                "declared COMPLETE_BODY or PARTIAL path. It does not complete the "
                "ResearchTask or authorize hypothesis, causal, or clinical claims."
            ),
        }

    def submit_research_task_report_proposal(
        self,
        task_id: str,
        report_writing_packet_id: str,
        proposer_id: str,
        report: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Bind report identity and submit one source-bound E2p proposal."""

        runs_root = self._e2n_runs_root()
        workflow = ResearchTaskReportWorkflow(runs_root)
        workflow_id = None
        try:
            proposal = _bind_research_task_report_id(report)
            result = workflow.submit_proposal(
                task_id=task_id,
                report_writing_packet_id=report_writing_packet_id,
                proposer_id=proposer_id,
                report=proposal,
            )
            workflow_id = result.get("workflow_id")
            if "research_task_report_manifest" in result:
                return _compact_e2p_terminal_result(
                    workflow=workflow,
                    result=result,
                )
            bundle = ResearchTaskReportWritingInputStore(runs_root).verify_current(
                task_id=task_id,
                report_writing_packet_id=report_writing_packet_id,
            )
            proposal_artifact = workflow.store.reference(
                workflow.store.stage_path(
                    task_id=task_id,
                    workflow_id=str(result["workflow_id"]),
                    artifact_type="research_task_report_proposal",
                ),
                artifact_type="research_task_report_proposal",
            )
        except (
            ResearchTaskReportSemanticError,
            ResearchTaskReportWorkflowError,
            ResearchTaskReportWritingInputError,
            RunEventError,
        ) as error:
            recovery_identity = (
                f" Persisted workflow_id={workflow_id}." if isinstance(workflow_id, str) else ""
            )
            raise E2pHostBridgeError(
                _safe_task_completion_error_message(error, runs_root) + recovery_identity
            ) from error
        except OSError as error:
            recovery_identity = (
                f" Persisted workflow_id={workflow_id}." if isinstance(workflow_id, str) else ""
            )
            raise E2pHostBridgeError(
                "E2p report proposal could not persist its immutable stages" + recovery_identity
            ) from error

        compact_result = {
            key: value for key, value in result.items() if key != "proposal_semantic_check"
        }
        return {
            **compact_result,
            "proposal_artifact": proposal_artifact,
            "independent_review_packet": {
                "writing_packet": bundle.packet,
                "report_proposal": proposal,
                "proposal_semantic_check": result["proposal_semantic_check"],
            },
            "instructions": (
                "Give independent_review_packet and review_contract to a reviewer "
                "whose identity differs from proposer_id. The reviewer must inspect "
                "all six dimensions and then call finalize_research_task_report_review."
            ),
        }

    def finalize_research_task_report_review(
        self,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record one independent review of an exact E2p report proposal."""

        runs_root = self._e2n_runs_root()
        workflow = ResearchTaskReportWorkflow(runs_root)
        try:
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=scientific_review,
            )
            if "research_task_report_manifest" in result:
                return _compact_e2p_terminal_result(
                    workflow=workflow,
                    result=result,
                )
            receipt = workflow.store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_report_workflow_packet",
            )
            proposal = workflow.store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_report_proposal",
            )
            semantic_check = workflow.store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_report_proposal_semantic_check",
            )
            review = workflow.store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_report_independent_review",
            )
            bundle = ResearchTaskReportWritingInputStore(runs_root).verify_current(
                task_id=task_id,
                report_writing_packet_id=str(receipt["source_report_writing_packet_id"]),
            )
        except (
            ResearchTaskReportWorkflowError,
            ResearchTaskReportWritingInputError,
            RunEventError,
        ) as error:
            raise E2pHostBridgeError(
                _safe_task_completion_error_message(error, runs_root)
            ) from error
        except OSError as error:
            raise E2pHostBridgeError(
                "E2p independent review could not persist its immutable stage"
            ) from error

        return {
            **result,
            "researcher_decision_packet": {
                "writing_packet": bundle.packet,
                "report_proposal": proposal,
                "proposal_semantic_check": semantic_check,
                "independent_review": review,
            },
            "instructions": (
                "Only a researcher whose identity differs from both proposer and "
                "reviewer may inspect researcher_decision_packet and call "
                "confirm_research_task_report_decision. APPROVE requires every "
                "returned confirmation; E2p approval only opens E2q."
            ),
        }

    def confirm_research_task_report_decision(
        self,
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Record the researcher E2p decision and return compact terminal identity."""

        runs_root = self._e2n_runs_root()
        workflow = ResearchTaskReportWorkflow(runs_root)
        try:
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=workflow_id,
                researcher_decision=researcher_decision,
            )
            return _compact_e2p_terminal_result(
                workflow=workflow,
                result=result,
            )
        except (
            ResearchTaskReportWorkflowError,
            ResearchTaskReportWritingInputError,
            RunEventError,
        ) as error:
            raise E2pHostBridgeError(
                _safe_task_completion_error_message(error, runs_root)
            ) from error
        except OSError as error:
            raise E2pHostBridgeError(
                "E2p researcher decision could not persist its immutable terminal"
            ) from error

    @staticmethod
    def propose_capability_update(
        task_id: str,
        candidate_request: Mapping[str, Any],
    ) -> dict[str, Any]:
        request = dict(candidate_request)
        baseline_payload = request.pop("baseline_artifacts", None)
        if not isinstance(baseline_payload, list):
            raise TypeError("baseline_artifacts must be an array")
        baseline_artifacts = tuple(
            ArtifactReference.from_dict(dict(_require_mapping(item))) for item in baseline_payload
        )
        verifier_profile_id = _pop_required_string(
            request,
            "verifier_profile_id",
        )
        profiles = (
            LifelinesCoxCrosscheckProfile(),
            LifelinesCoxCrosscheckProfileV2(),
        )
        profile = next(
            (item for item in profiles if item.profile_id == verifier_profile_id),
            None,
        )
        if profile is None:
            raise ValueError("Candidate verifier profile is not allow-listed")
        project_root = Path(__file__).resolve().parents[2]
        result = CandidateBuilder(store=CandidateUpdateStore(_runs_root())).propose(
            task_id=task_id,
            submitted_by=_pop_required_string(request, "submitted_by"),
            update_kind=UpdateKind(_pop_required_string(request, "update_kind")),
            target_capability_id=_pop_required_string(
                request,
                "target_capability_id",
            ),
            current_capability_version=_pop_required_string(
                request,
                "current_capability_version",
            ),
            proposed_capability_version=_pop_required_string(
                request,
                "proposed_capability_version",
            ),
            candidate_name=_pop_required_string(request, "candidate_name"),
            package_name=_pop_required_string(request, "package_name"),
            package_version=_pop_required_string(request, "package_version"),
            package_index_url=_pop_required_string(
                request,
                "package_index_url",
            ),
            distribution_filename=_pop_required_string(
                request,
                "distribution_filename",
            ),
            distribution_sha256=_pop_required_string(
                request,
                "distribution_sha256",
            ),
            declared_license=_pop_required_string(request, "declared_license"),
            source_url=_pop_required_string(request, "source_url"),
            purpose=_pop_required_string(request, "purpose"),
            expected_benefits=_required_string_tuple(
                request.pop("expected_benefits", None),
                "expected_benefits",
            ),
            known_risks=_required_string_tuple(
                request.pop("known_risks", None),
                "known_risks",
            ),
            verifier_profile_id=verifier_profile_id,
            verifier_profile_sha256=profile.contract_sha256(project_root=project_root),
            baseline_artifacts=baseline_artifacts,
            max_attempts=int(request.pop("max_attempts", 2)),
        )
        if request:
            raise ValueError(f"Unknown Candidate request fields: {sorted(request)}")
        return {
            "status": "CAPABILITY_UPDATE_PROPOSED",
            "can_evaluate": False,
            "can_approve": False,
            "can_write_production_registry": False,
            **result,
        }

    def search_pubmed(
        self,
        query: str,
        task_id: str,
        *,
        retmax: int = 20,
        sort: str = "relevance",
        source_decomposition_bundle_id: str | None = None,
        research_question_graph_id: str | None = None,
        research_question_node_id: str | None = None,
    ) -> dict[str, Any]:
        provenance_identity = (
            source_decomposition_bundle_id,
            research_question_graph_id,
            research_question_node_id,
        )
        if any(value is not None for value in provenance_identity) and not all(
            value is not None for value in provenance_identity
        ):
            raise ValueError(
                "Question-bound PubMed search requires decomposition bundle, "
                "question graph, and question node identities together"
            )
        request: PubMedSearchRequest | QuestionBoundPubMedSearchRequest
        if all(value is not None for value in provenance_identity):
            assert source_decomposition_bundle_id is not None
            assert research_question_graph_id is not None
            assert research_question_node_id is not None
            request = QuestionBoundPubMedSearchRequest(
                query=query,
                retmax=retmax,
                sort=sort,
                source_decomposition_bundle_id=source_decomposition_bundle_id,
                research_question_graph_id=research_question_graph_id,
                research_question_node_id=research_question_node_id,
            )
        else:
            request = PubMedSearchRequest(query=query, retmax=retmax, sort=sort)
        store = EvidenceArtifactStore(self._e2n_runs_root())
        CoordinatorManagedEvidencePolicy(self._e2n_runs_root()).assert_direct_access_allowed(
            task_id=task_id,
            artifact_store_root=store.root,
        )
        return (
            PubMedEUtilitiesAdapter()
            .search(
                request,
                artifact_store=store,
                task_id=task_id,
            )
            .to_dict()
        )

    def verify_pubmed_citations(
        self,
        task_id: str,
        evidence_manifest_id: str,
    ) -> dict[str, Any]:
        store = EvidenceArtifactStore(self._e2n_runs_root())
        CoordinatorManagedEvidencePolicy(self._e2n_runs_root()).assert_direct_access_allowed(
            task_id=task_id,
            artifact_store_root=store.root,
        )
        evidence_manifest = store.load_evidence_manifest(
            task_id=task_id,
            manifest_id=evidence_manifest_id,
        )
        return PubMedCitationVerifier().verify(evidence_manifest, artifact_store=store).to_dict()

    def prepare_pubmed_relevance_screening(
        self,
        task_id: str,
        evidence_manifest_id: str,
        citation_verification_id: str,
        research_question_graph_id: str,
        research_question_node_id: str,
        research_question: str,
    ) -> dict[str, Any]:
        store = EvidenceArtifactStore(self._e2n_runs_root())
        CoordinatorManagedEvidencePolicy(self._e2n_runs_root()).assert_relevance_prepare_allowed(
            task_id=task_id,
            artifact_store_root=store.root,
            evidence_manifest_id=evidence_manifest_id,
            citation_verification_id=citation_verification_id,
        )
        return PubMedRelevanceWorkflow(evidence_store=store).prepare(
            task_id=task_id,
            evidence_manifest_id=evidence_manifest_id,
            citation_verification_id=citation_verification_id,
            research_question_graph_id=research_question_graph_id,
            research_question_node_id=research_question_node_id,
            research_question=research_question,
        )

    def submit_pubmed_relevance_proposal(
        self,
        task_id: str,
        workflow_id: str,
        relevance_proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        store = EvidenceArtifactStore(self._e2n_runs_root())
        CoordinatorManagedEvidencePolicy(
            self._e2n_runs_root()
        ).assert_relevance_workflow_access_allowed(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_store_root=store.root,
        )
        return PubMedRelevanceWorkflow(evidence_store=store).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            relevance_proposal=relevance_proposal,
        )

    def finalize_pubmed_relevance_review(
        self,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        store = EvidenceArtifactStore(self._e2n_runs_root())
        CoordinatorManagedEvidencePolicy(
            self._e2n_runs_root()
        ).assert_relevance_workflow_access_allowed(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_store_root=store.root,
        )
        return PubMedRelevanceWorkflow(evidence_store=store).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    def prepare_pubmed_claim_direction_screening(
        self,
        task_id: str,
        claim_binding_workflow_id: str,
        claim_binding_id: str,
        claim_id: str,
    ) -> dict[str, Any]:
        runs_root = self._e2n_runs_root()
        CoordinatorManagedClaimLineagePolicy(runs_root).assert_claim_direction_prepare_allowed(
            task_id=task_id,
            claim_binding_workflow_id=claim_binding_workflow_id,
            claim_binding_id=claim_binding_id,
        )
        return PubMedClaimDirectionWorkflow(runs_root=runs_root).prepare(
            task_id=task_id,
            claim_binding_workflow_id=claim_binding_workflow_id,
            claim_binding_id=claim_binding_id,
            claim_id=claim_id,
        )

    def prepare_pubmed_explicit_claim_binding(
        self,
        task_id: str,
        relevance_workflow_id: str,
        relevance_screening_id: str,
        attempt_label: str = "initial",
    ) -> dict[str, Any]:
        runs_root = self._e2n_runs_root()
        CoordinatorManagedClaimLineagePolicy(runs_root).assert_explicit_claim_prepare_allowed(
            task_id=task_id,
            relevance_workflow_id=relevance_workflow_id,
            relevance_screening_id=relevance_screening_id,
        )
        return PubMedExplicitClaimBindingWorkflow(runs_root=runs_root).prepare(
            task_id=task_id,
            relevance_workflow_id=relevance_workflow_id,
            relevance_screening_id=relevance_screening_id,
            attempt_label=attempt_label,
        )

    def submit_pubmed_explicit_claim_proposal(
        self,
        task_id: str,
        workflow_id: str,
        explicit_claim_proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        runs_root = self._e2n_runs_root()
        CoordinatorManagedClaimLineagePolicy(
            runs_root
        ).assert_explicit_claim_workflow_access_allowed(
            task_id=task_id,
            workflow_id=workflow_id,
        )
        return PubMedExplicitClaimBindingWorkflow(runs_root=runs_root).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            explicit_claim_proposal=explicit_claim_proposal,
        )

    def finalize_pubmed_explicit_claim_review(
        self,
        task_id: str,
        workflow_id: str,
        explicit_claim_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        runs_root = self._e2n_runs_root()
        CoordinatorManagedClaimLineagePolicy(
            runs_root
        ).assert_explicit_claim_workflow_access_allowed(
            task_id=task_id,
            workflow_id=workflow_id,
        )
        return PubMedExplicitClaimBindingWorkflow(runs_root=runs_root).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            explicit_claim_review=explicit_claim_review,
        )

    def submit_pubmed_claim_direction_proposal(
        self,
        task_id: str,
        workflow_id: str,
        claim_direction_proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        runs_root = self._e2n_runs_root()
        CoordinatorManagedClaimLineagePolicy(
            runs_root
        ).assert_claim_direction_workflow_access_allowed(
            task_id=task_id,
            workflow_id=workflow_id,
        )
        return PubMedClaimDirectionWorkflow(runs_root=runs_root).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            claim_direction_proposal=claim_direction_proposal,
        )

    def finalize_pubmed_claim_direction_review(
        self,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        runs_root = self._e2n_runs_root()
        CoordinatorManagedClaimLineagePolicy(
            runs_root
        ).assert_claim_direction_workflow_access_allowed(
            task_id=task_id,
            workflow_id=workflow_id,
        )
        return PubMedClaimDirectionWorkflow(runs_root=runs_root).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def prepare_evidence_plan_scientific_review(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanScientificReviewWorkflow(_runs_root()).prepare(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
        )

    @staticmethod
    def submit_evidence_plan_scientific_review_proposal(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        proposal_submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanScientificReviewWorkflow(_runs_root()).check_proposal(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            proposal_submission=proposal_submission,
        )

    @staticmethod
    def finalize_evidence_plan_scientific_review(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        scientific_review_proposal: Mapping[str, Any],
        deterministic_check: Mapping[str, Any],
        review_submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanScientificReviewWorkflow(_runs_root()).finalize_review(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            scientific_review_proposal=scientific_review_proposal,
            deterministic_check=deterministic_check,
            review_submission=review_submission,
        )

    @staticmethod
    def get_current_evidence_plan_scientific_review(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanScientificReviewWorkflow(_runs_root()).load_current(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
        )

    @staticmethod
    def prepare_evidence_plan_researcher_approval(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanResearcherApprovalGate(_runs_root()).prepare(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
        )

    @staticmethod
    def confirm_evidence_plan_researcher_decision(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        approved_experimental_capabilities: list[str],
        reviewed_exact_candidate_and_scientific_review: bool,
        reviewed_all_five_work_nodes: bool,
        reviewed_all_experimental_capabilities: bool,
        confirms_current_state_revalidation_required: bool,
        confirms_claim_truth_and_full_text_risk_of_bias_not_assessed: bool,
        confirms_no_plan_persistence_or_execution_authority: bool,
        decision_source: str = "EXPLICIT_RESEARCHER_INPUT",
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanResearcherApprovalGate(_runs_root()).decide(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
            action=action,
            researcher_id=researcher_id,
            decision_reason=decision_reason,
            approved_experimental_capabilities=(approved_experimental_capabilities),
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

    @staticmethod
    def get_current_evidence_plan_researcher_approval_check(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanResearcherApprovalGate(_runs_root()).load_current_check(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
        )

    @staticmethod
    def get_current_evidence_plan_researcher_decision(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
        evidence_plan_researcher_decision_id: str,
    ) -> dict[str, Any]:
        request = evidence_aware_plan_candidate_request_from_payload(candidate_request)
        return EvidencePlanResearcherApprovalGate(_runs_root()).load_current_decision(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
            evidence_plan_researcher_decision_id=(evidence_plan_researcher_decision_id),
        )

    @staticmethod
    def prepare_evidence_plan_v5_persistence(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
        evidence_plan_researcher_decision_id: str,
    ) -> dict[str, Any]:
        request = EvidencePlanV5Request(
            candidate_request=evidence_aware_plan_candidate_request_from_payload(candidate_request),
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
            evidence_plan_researcher_decision_id=(evidence_plan_researcher_decision_id),
        )
        return EvidencePlanV5Workflow(_runs_root()).prepare(request)

    @staticmethod
    def persist_evidence_plan_v5(
        candidate_request: Mapping[str, Any],
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
        evidence_plan_researcher_decision_id: str,
    ) -> dict[str, Any]:
        request = EvidencePlanV5Request(
            candidate_request=evidence_aware_plan_candidate_request_from_payload(candidate_request),
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
            evidence_plan_researcher_decision_id=(evidence_plan_researcher_decision_id),
        )
        return EvidencePlanV5Workflow(_runs_root()).persist(request)

    @staticmethod
    def get_current_evidence_plan_v5(
        task_id: str,
        plan_id: str,
    ) -> dict[str, Any]:
        return EvidencePlanV5Workflow(_runs_root()).load_current(
            task_id=task_id,
            plan_id=plan_id,
        )

    @staticmethod
    def prepare_evidence_completion_materialization_validation(
        task_id: str,
        plan_id: str,
        work_node_id: str,
        completion_import_researcher_decision_id: str,
    ) -> dict[str, Any]:
        """Preview a read-only, closed-authority validation candidate."""

        request = EvidenceMaterializationValidationRequest(
            task_id=task_id,
            plan_id=plan_id,
            work_node_id=work_node_id,
            completion_import_researcher_decision_id=(completion_import_researcher_decision_id),
        )
        return EvidenceMaterializationValidationStore(_runs_root()).prepare(request)

    @staticmethod
    def persist_evidence_completion_materialization_validation(
        task_id: str,
        plan_id: str,
        work_node_id: str,
        completion_import_researcher_decision_id: str,
    ) -> dict[str, Any]:
        """Persist validation evidence without materializing a completion."""

        request = EvidenceMaterializationValidationRequest(
            task_id=task_id,
            plan_id=plan_id,
            work_node_id=work_node_id,
            completion_import_researcher_decision_id=(completion_import_researcher_decision_id),
        )
        return EvidenceMaterializationValidationStore(_runs_root()).persist(request)

    @staticmethod
    def get_current_evidence_completion_materialization_validation(
        task_id: str,
        materialization_validation_id: str,
    ) -> dict[str, Any]:
        """Replay one persisted validation against all current source authority."""

        return EvidenceMaterializationValidationStore(_runs_root()).load_current(
            task_id=task_id,
            materialization_validation_id=materialization_validation_id,
        )

    @staticmethod
    def get_deployment_identity_assurance_policy_catalog() -> dict[str, Any]:
        """Return reference profiles without selecting or activating one."""

        return IdentityAssurancePolicyCatalog().load()

    @staticmethod
    def inspect_identity_adapter_verification_readiness(
        adapter_id: str,
        selected_profile_id: str,
    ) -> dict[str, Any]:
        """Inspect descriptor/record readiness without executing an adapter."""

        return IdentityAdapterRegistry().inspect(
            adapter_id=adapter_id,
            selected_profile_id=selected_profile_id,
        )

    @staticmethod
    def prepare_deployment_identity_policy_selection(
        deployment_instance_id: str,
        selected_profile_id: str,
    ) -> dict[str, Any]:
        """Preview a reference-profile check without persisting or activating it."""

        return IdentityPolicySelectionValidator().preview(
            deployment_instance_id=deployment_instance_id,
            selected_profile_id=selected_profile_id,
        )

    @staticmethod
    def prepare_pubmed_evidence_appraisal(
        task_id: str,
        direction_workflow_id: str,
        direction_screening_id: str,
    ) -> dict[str, Any]:
        return PubMedEvidenceAppraisalWorkflow(runs_root=_runs_root()).prepare(
            task_id=task_id,
            direction_workflow_id=direction_workflow_id,
            direction_screening_id=direction_screening_id,
        )

    @staticmethod
    def submit_pubmed_evidence_appraisal_proposal(
        task_id: str,
        workflow_id: str,
        evidence_appraisal_proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return PubMedEvidenceAppraisalWorkflow(runs_root=_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            evidence_appraisal_proposal=evidence_appraisal_proposal,
        )

    @staticmethod
    def finalize_pubmed_evidence_appraisal_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return PubMedEvidenceAppraisalWorkflow(runs_root=_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def materialize_pubmed_full_text_appraisal_inputs(
        task_id: str,
        appraisal_workflow_id: str,
        appraisal_id: str,
        user_provided_full_text_inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return PubMedFullTextMethodWorkflow(
            runs_root=_runs_root(),
            adapter=PubMedEUtilitiesAdapter(),
            local_full_text_root=_user_full_text_root(),
        ).materialize(
            task_id=task_id,
            appraisal_workflow_id=appraisal_workflow_id,
            appraisal_id=appraisal_id,
            user_provided_full_text_inputs=user_provided_full_text_inputs,
        )

    @staticmethod
    def materialize_official_appraisal_method_materials(
        task_id: str,
        full_text_workflow_id: str,
        full_text_materialization_id: str,
    ) -> dict[str, Any]:
        return OfficialMethodMaterialWorkflow(
            runs_root=_runs_root(),
            cache_root=_method_material_cache_root(),
            downloader=HTTPMethodMaterialDownloadClient(),
        ).materialize(
            task_id=task_id,
            full_text_workflow_id=full_text_workflow_id,
            full_text_materialization_id=full_text_materialization_id,
        )

    @staticmethod
    def prepare_external_prognostic_appraisal_import(
        task_id: str,
        full_text_workflow_id: str,
        full_text_materialization_id: str,
        intended_use: str,
        local_file_sha256: str | None = None,
        attempt_number: int = 1,
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).prepare(
            task_id=task_id,
            full_text_workflow_id=full_text_workflow_id,
            full_text_materialization_id=full_text_materialization_id,
            intended_use=intended_use,
            local_file_sha256=local_file_sha256,
            attempt_number=attempt_number,
        )

    @staticmethod
    def submit_external_appraisal_assessor_one(
        task_id: str,
        workflow_id: str,
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).submit_assessor_one(
            task_id=task_id,
            workflow_id=workflow_id,
            submission=submission,
        )

    @staticmethod
    def submit_external_appraisal_assessor_two(
        task_id: str,
        workflow_id: str,
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).submit_assessor_two(
            task_id=task_id,
            workflow_id=workflow_id,
            submission=submission,
        )

    @staticmethod
    def submit_external_appraisal_adjudication(
        task_id: str,
        workflow_id: str,
        adjudication: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).submit_adjudication(
            task_id=task_id,
            workflow_id=workflow_id,
            adjudication=adjudication,
        )

    @staticmethod
    def recheck_external_appraisal_import(
        task_id: str,
        workflow_id: str,
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).deterministic_recheck(
            task_id=task_id,
            workflow_id=workflow_id,
        )

    @staticmethod
    def submit_external_appraisal_scientific_review(
        task_id: str,
        workflow_id: str,
        review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).submit_scientific_review(
            task_id=task_id,
            workflow_id=workflow_id,
            review=review,
        )

    @staticmethod
    def confirm_external_appraisal_researcher_decision(
        task_id: str,
        workflow_id: str,
        decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            decision=decision,
        )

    @staticmethod
    def get_current_external_appraisal_import_state(
        task_id: str,
        workflow_id: str,
    ) -> dict[str, Any]:
        return ExternalPrognosticAppraisalImportWorkflow(_runs_root()).current_state(
            task_id=task_id,
            workflow_id=workflow_id,
        )

    @staticmethod
    def prepare_appraisal_dossier_section_selection(
        task_id: str,
        method_material_workflow_id: str,
        method_material_resolution_id: str,
    ) -> dict[str, Any]:
        return AppraisalTargetDossierWorkflow(_runs_root()).prepare(
            task_id=task_id,
            method_material_workflow_id=method_material_workflow_id,
            method_material_resolution_id=method_material_resolution_id,
        )

    @staticmethod
    def materialize_appraisal_dossier_context(
        task_id: str,
        workflow_id: str,
        section_selection: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AppraisalTargetDossierWorkflow(_runs_root()).materialize_context(
            task_id=task_id,
            workflow_id=workflow_id,
            section_selection=section_selection,
        )

    @staticmethod
    def submit_appraisal_dossier_proposal(
        task_id: str,
        workflow_id: str,
        appraisal_dossier_proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AppraisalTargetDossierWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            appraisal_dossier_proposal=appraisal_dossier_proposal,
        )

    @staticmethod
    def finalize_appraisal_dossier_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AppraisalTargetDossierWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_appraisal_target(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AppraisalTargetDossierWorkflow(_runs_root()).confirm_target(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_robins_e_domain_section_selection(
        task_id: str,
        dossier_workflow_id: str,
        dossier_id: str,
    ) -> dict[str, Any]:
        return ROBINSEDomainAppraisalWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).prepare(
            task_id=task_id,
            dossier_workflow_id=dossier_workflow_id,
            dossier_id=dossier_id,
        )

    @staticmethod
    def materialize_robins_e_domain_context(
        task_id: str,
        workflow_id: str,
        section_selection: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ROBINSEDomainAppraisalWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).materialize_context(
            task_id=task_id,
            workflow_id=workflow_id,
            section_selection=section_selection,
        )

    @staticmethod
    def read_robins_e_domain_method_context(
        task_id: str,
        workflow_id: str,
        domain_id: str,
        assessor_role: str,
        assessment_context_id: str,
    ) -> dict[str, Any]:
        return ROBINSEDomainAppraisalWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).read_method_context(
            task_id=task_id,
            workflow_id=workflow_id,
            domain_id=domain_id,
            assessor_role=assessor_role,
            assessment_context_id=assessment_context_id,
        )

    @staticmethod
    def submit_robins_e_assessor_one_draft(
        task_id: str,
        workflow_id: str,
        draft: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ROBINSEDomainAppraisalWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).submit_assessor_one(
            task_id=task_id,
            workflow_id=workflow_id,
            draft=draft,
        )

    @staticmethod
    def submit_robins_e_assessor_two_draft(
        task_id: str,
        workflow_id: str,
        draft: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ROBINSEDomainAppraisalWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).submit_assessor_two(
            task_id=task_id,
            workflow_id=workflow_id,
            draft=draft,
        )

    @staticmethod
    def prepare_robins_e_domain_adjudication(
        task_id: str,
        domain_workflow_id: str,
        draft_bundle_id: str,
    ) -> dict[str, Any]:
        return ROBINSEDomainAdjudicationWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).prepare(
            task_id=task_id,
            domain_workflow_id=domain_workflow_id,
            draft_bundle_id=draft_bundle_id,
        )

    @staticmethod
    def read_robins_e_adjudication_method_context(
        task_id: str,
        workflow_id: str,
        scope_id: str,
        adjudicator_id: str,
        adjudication_context_id: str,
    ) -> dict[str, Any]:
        return ROBINSEDomainAdjudicationWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).read_method_context(
            task_id=task_id,
            workflow_id=workflow_id,
            scope_id=scope_id,
            adjudicator_id=adjudicator_id,
            adjudication_context_id=adjudication_context_id,
        )

    @staticmethod
    def submit_robins_e_adjudication_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ROBINSEDomainAdjudicationWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_robins_e_researcher_adjudication(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ROBINSEDomainAdjudicationWorkflow(
            _runs_root(),
            method_cache_root=_method_material_cache_root(),
        ).finalize_researcher_adjudication(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_body_of_evidence_assembly(
        task_id: str,
        adjudication_workflow_id: str,
        adjudication_id: str,
    ) -> dict[str, Any]:
        return BodyEvidenceAssemblyWorkflow(_runs_root()).prepare(
            task_id=task_id,
            adjudication_workflow_id=adjudication_workflow_id,
            adjudication_id=adjudication_id,
        )

    @staticmethod
    def submit_body_of_evidence_assembly_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return BodyEvidenceAssemblyWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_body_of_evidence_assembly_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return BodyEvidenceAssemblyWorkflow(_runs_root()).finalize_scientific_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_body_of_evidence_assembly(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return BodyEvidenceAssemblyWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_evidence_synthesis(
        task_id: str,
        body_workflow_id: str,
        assembly_id: str,
    ) -> dict[str, Any]:
        return EvidenceSynthesisWorkflow(_runs_root()).prepare(
            task_id=task_id,
            body_workflow_id=body_workflow_id,
            assembly_id=assembly_id,
        )

    @staticmethod
    def execute_evidence_synthesis(
        task_id: str,
        workflow_id: str,
    ) -> dict[str, Any]:
        return EvidenceSynthesisWorkflow(_runs_root()).execute(
            task_id=task_id,
            workflow_id=workflow_id,
        )

    @staticmethod
    def submit_evidence_synthesis_interpretation(
        task_id: str,
        workflow_id: str,
        interpretation: Mapping[str, Any],
    ) -> dict[str, Any]:
        return EvidenceSynthesisWorkflow(_runs_root()).submit_interpretation(
            task_id=task_id,
            workflow_id=workflow_id,
            interpretation=interpretation,
        )

    @staticmethod
    def finalize_evidence_synthesis_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return EvidenceSynthesisWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_evidence_synthesis(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return EvidenceSynthesisWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_grade_certainty_assessment(
        task_id: str,
        synthesis_workflow_id: str,
        synthesis_id: str,
    ) -> dict[str, Any]:
        return EvidenceCertaintyWorkflow(_runs_root()).prepare(
            task_id=task_id,
            synthesis_workflow_id=synthesis_workflow_id,
            synthesis_id=synthesis_id,
        )

    @staticmethod
    def submit_grade_certainty_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return EvidenceCertaintyWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_grade_certainty_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return EvidenceCertaintyWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_grade_certainty_assessment(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return EvidenceCertaintyWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_claim_ledger_admission(
        task_id: str,
        certainty_workflow_id: str,
        certainty_id: str,
    ) -> dict[str, Any]:
        return ClaimLedgerAdmissionWorkflow(_runs_root()).prepare(
            task_id=task_id,
            certainty_workflow_id=certainty_workflow_id,
            certainty_id=certainty_id,
        )

    @staticmethod
    def submit_claim_record_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ClaimLedgerAdmissionWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_claim_admission_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ClaimLedgerAdmissionWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_claim_ledger_admission(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ClaimLedgerAdmissionWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_analysis_result_admission(
        task_id: str,
        analysis_id: str,
    ) -> dict[str, Any]:
        return AnalysisResultAdmissionWorkflow(_runs_root()).prepare(
            task_id=task_id,
            analysis_id=analysis_id,
        )

    @staticmethod
    def submit_analysis_result_claim_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AnalysisResultAdmissionWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_analysis_result_admission_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AnalysisResultAdmissionWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_analysis_result_admission(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AnalysisResultAdmissionWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_analysis_result_report_consumption(
        task_id: str,
        record_id: str,
    ) -> dict[str, Any]:
        return AnalysisResultReportConsumptionWorkflow(_runs_root()).prepare(
            task_id=task_id,
            record_id=record_id,
        )

    @staticmethod
    def submit_analysis_result_report_block_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AnalysisResultReportConsumptionWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_analysis_result_report_block_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AnalysisResultReportConsumptionWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_analysis_result_report_block(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return AnalysisResultReportConsumptionWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_inference_hypothesis_report_consumption(
        task_id: str,
        pair_id: str,
    ) -> dict[str, Any]:
        return InferenceHypothesisReportConsumptionWorkflow(_runs_root()).prepare(
            task_id=task_id,
            pair_id=pair_id,
        )

    @staticmethod
    def submit_inference_hypothesis_report_block_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return InferenceHypothesisReportConsumptionWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_inference_hypothesis_report_block_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return InferenceHypothesisReportConsumptionWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_inference_hypothesis_report_block(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return InferenceHypothesisReportConsumptionWorkflow(
            _runs_root()
        ).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_integrated_research_report_assembly(
        task_id: str,
        source_e2l_workflow_id: str,
        source_e2l_consumption_id: str,
    ) -> dict[str, Any]:
        return IntegratedResearchReportAssemblyWorkflow(_runs_root()).prepare(
            task_id=task_id,
            source_e2l_workflow_id=source_e2l_workflow_id,
            source_e2l_consumption_id=source_e2l_consumption_id,
        )

    @staticmethod
    def submit_integrated_research_report_draft(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return IntegratedResearchReportAssemblyWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_integrated_research_report_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return IntegratedResearchReportAssemblyWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_integrated_research_report(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return IntegratedResearchReportAssemblyWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_research_task_terminal_decision(
        task_id: str,
        coverage_matrix_id: str,
        confirm_no_approved_e2p_report: bool,
        report_workflow_id: str | None = None,
        report_result_id: str | None = None,
    ) -> dict[str, Any]:
        _validate_e2q_report_binding(
            confirm_no_approved_e2p_report=confirm_no_approved_e2p_report,
            report_workflow_id=report_workflow_id,
            report_result_id=report_result_id,
        )
        return ResearchTaskTerminalDecisionWorkflow(_runs_root()).prepare(
            task_id=task_id,
            coverage_matrix_id=coverage_matrix_id,
            report_workflow_id=report_workflow_id,
            report_result_id=report_result_id,
        )

    @staticmethod
    def decide_research_task_terminal(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ResearchTaskTerminalDecisionWorkflow(_runs_root()).decide(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_claim_ledger_report_consumption(
        task_id: str,
        record_id: str,
    ) -> dict[str, Any]:
        return ClaimLedgerReportConsumptionWorkflow(_runs_root()).prepare(
            task_id=task_id,
            record_id=record_id,
        )

    @staticmethod
    def submit_report_evidence_block_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ClaimLedgerReportConsumptionWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_report_evidence_block_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ClaimLedgerReportConsumptionWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_report_evidence_block(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ClaimLedgerReportConsumptionWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_research_report_assembly(
        task_id: str,
        consumption_ids: list[str],
    ) -> dict[str, Any]:
        return ResearchReportAssemblyWorkflow(_runs_root()).prepare(
            task_id=task_id,
            consumption_ids=consumption_ids,
        )

    @staticmethod
    def submit_research_report_draft(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ResearchReportAssemblyWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_research_report_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ResearchReportAssemblyWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_research_report(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return ResearchReportAssemblyWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_combined_research_report_assembly(
        task_id: str,
        evidence_consumption_ids: list[str],
        analysis_consumption_ids: list[str],
    ) -> dict[str, Any]:
        return CombinedResearchReportAssemblyWorkflow(_runs_root()).prepare(
            task_id=task_id,
            evidence_consumption_ids=evidence_consumption_ids,
            analysis_consumption_ids=analysis_consumption_ids,
        )

    @staticmethod
    def submit_combined_research_report_draft(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return CombinedResearchReportAssemblyWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_combined_research_report_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return CombinedResearchReportAssemblyWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_combined_research_report(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return CombinedResearchReportAssemblyWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    @staticmethod
    def prepare_cross_source_inference_admission(
        task_id: str,
        source_report_workflow_id: str,
        source_report_assembly_id: str,
    ) -> dict[str, Any]:
        return CrossSourceInferenceAdmissionWorkflow(_runs_root()).prepare(
            task_id=task_id,
            source_report_workflow_id=source_report_workflow_id,
            source_report_assembly_id=source_report_assembly_id,
        )

    @staticmethod
    def submit_cross_source_inference_proposal(
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        return CrossSourceInferenceAdmissionWorkflow(_runs_root()).submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            proposal=proposal,
        )

    @staticmethod
    def finalize_cross_source_inference_review(
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        return CrossSourceInferenceAdmissionWorkflow(_runs_root()).finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=scientific_review,
        )

    @staticmethod
    def confirm_cross_source_inference_admission(
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        return CrossSourceInferenceAdmissionWorkflow(_runs_root()).confirm_researcher_decision(
            task_id=task_id,
            workflow_id=workflow_id,
            researcher_decision=researcher_decision,
        )

    def _build_question_graph(
        self,
        request: DispatchRequest,
        dispatch: DispatchDecision,
        research_intent: Mapping[str, Any],
        selected_nodes: list[Mapping[str, Any]],
    ) -> ResearchQuestionGraph:
        return ScientificDecomposer(
            intent_extractor=StructuredResearchIntentExtractor(
                _StaticIntentClient(research_intent)
            ),
            question_composer=StructuredQuestionGraphComposer(
                _StaticQuestionGraphClient(selected_nodes)
            ),
            registry_path=self._registry_path,
        ).decompose(request, dispatch)

    def _focused_sources(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
    ) -> tuple[ResearchQuestionGraph, ScientificReview]:
        bundle = TaskDecompositionBundleStore(self._e2n_runs_root()).load(
            task_id=task_id,
            decomposition_bundle_id=decomposition_bundle_id,
        )
        try:
            graph = research_question_graph_from_payload(bundle.question_graph)
            review = scientific_review_from_payload(bundle.scientific_review)
        except FocusedPlanError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise FocusedPlanError("Focused source bundle cannot be reconstructed") from error
        return graph, review

    def _build_current_evidence_entry_candidate(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
        selected_question_node_id: str,
        query: str,
        retmax: int,
        sort: str,
        query_rationale: str,
        entity_query_clause: str,
        included_concepts: tuple[str, ...],
        explicit_exclusions: tuple[str, ...],
        unresolved_context_handling: str,
        host_model_action_source_binding: Mapping[str, Any],
    ) -> tuple[
        EvidenceEntryCandidate,
        tuple[EvidenceEntryEligibleLane, ...],
        dict[str, Any],
    ]:
        source_binding = dict(host_model_action_source_binding)
        request = self._host_model_action_request(
            source_binding,
            expected_action="AUTHOR_EVIDENCE_ENTRY",
        )
        source_bundle = TaskDecompositionBundleStore(self._e2n_runs_root()).load(
            task_id=task_id,
            decomposition_bundle_id=decomposition_bundle_id,
        )
        if (
            request.get("schema_version") != "0.2.0"
            or request.get("task_id") != task_id
            or request.get("action_predecessor_artifact") != source_bundle.artifact_index_artifact
        ):
            raise EvidenceEntryCandidateError(
                "Evidence-entry Host request does not bind the source decomposition"
            )
        try:
            graph = research_question_graph_from_payload(source_bundle.question_graph)
            review = scientific_review_from_payload(source_bundle.scientific_review)
        except FocusedPlanError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise FocusedPlanError(
                "Evidence-entry source bundle cannot be reconstructed"
            ) from error
        retrieval = CapabilityRetriever(self._capability_registry).retrieve(
            graph,
            review,
        )
        runtime_registry = EvidenceRuntimeRegistry(self._capability_registry)
        eligible_lanes = evidence_entry_runtime_eligible_lanes(
            graph,
            review,
            retrieval,
            capability_registry=self._capability_registry,
            runtime_registry=runtime_registry,
        )
        matching_lanes = tuple(
            lane for lane in eligible_lanes if lane.node_id == selected_question_node_id
        )
        if len(matching_lanes) != 1:
            raise EvidenceEntryEligibilityError(
                "Selected question node is not one exact current Evidence lane"
            )
        candidate = build_evidence_entry_candidate(
            task_id=task_id,
            control_session_id=str(request["control_session_id"]),
            action_key_sha256=str(request["action_key_sha256"]),
            model_executor_identity_sha256=str(request["model_executor_identity_sha256"]),
            source_bundle=source_bundle,
            graph=graph,
            review=review,
            retrieval=retrieval,
            eligible_lane=matching_lanes[0],
            query=query,
            retmax=retmax,
            sort=sort,
            query_rationale=query_rationale,
            entity_query_clause=entity_query_clause,
            included_concepts=included_concepts,
            explicit_exclusions=explicit_exclusions,
            unresolved_context_handling=unresolved_context_handling,
            host_model_action_source_binding=source_binding,
            capability_registry=self._capability_registry,
            runtime_registry=runtime_registry,
        )
        return candidate, eligible_lanes, request

    def _e2n_runs_root(self) -> Path:
        """Return the established E2n-compatible task-completion runs root."""

        return self._e2n_runs_root_override or _runs_root()


def _focused_required_string(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise FocusedPlanError(f"Focused-plan field {field} must be a non-empty string")
    return value.strip()


def _focused_selections(
    value: object,
) -> tuple[FocusCapabilitySelection, ...]:
    if not isinstance(value, list) or not value:
        raise FocusedPlanError("Focused selections must be a non-empty array")
    required = {
        "node_id",
        "capability_id",
        "version",
        "focus_reason",
    }
    selections: list[FocusCapabilitySelection] = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) != required:
            raise FocusedPlanError(key_error("Each focused selection", item, required))
        selections.append(
            FocusCapabilitySelection(
                node_id=_focused_required_string(item, "node_id"),
                capability_id=_focused_required_string(item, "capability_id"),
                version=_focused_required_string(item, "version"),
                focus_reason=_focused_required_string(item, "focus_reason"),
            )
        )
    return tuple(selections)


def _focused_researcher_decision(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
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
        raise FocusedPlanError(key_error("Focused researcher decision", payload, expected)
            + "; action allowed values: [APPROVE_FOCUSED_EXECUTION]")
    if payload["action"] != FocusedExecutionDecisionAction.APPROVE_FOCUSED_EXECUTION:
        raise FocusedPlanError("Unsupported focused researcher decision action; allowed values: "
            "[APPROVE_FOCUSED_EXECUTION]. Required keys: " + str(sorted(expected)))
    for field in boolean_fields:
        if not isinstance(payload[field], bool):
            raise FocusedPlanError(f"Focused researcher attestation must be boolean: {field}. "
                f"Required keys: {sorted(expected)}")
    approvals = payload["approved_experimental_capabilities"]
    if not isinstance(approvals, list) or any(
        not isinstance(item, str) or not item.strip() for item in approvals
    ):
        raise FocusedPlanError("approved_experimental_capabilities must be an array of non-empty strings. "
            f"Required keys: {sorted(expected)}")
    try:
        researcher_id = _focused_required_string(payload, "researcher_id")
        decision_reason = _focused_required_string(payload, "decision_reason")
    except FocusedPlanError as error:
        raise FocusedPlanError(f"{error}. Required keys: {sorted(expected)}") from error
    return {
        "researcher_id": researcher_id,
        "decision_reason": decision_reason,
        **{field: payload[field] for field in boolean_fields},
        "approved_experimental_capabilities": tuple(item.strip() for item in approvals),
    }


def _focused_compilation_response(
    bundle: FocusedPlanCompilationBundle,
    *,
    status: str,
) -> dict[str, Any]:
    result = bundle.result
    manifest = result.manifest.to_dict()
    return {
        "status": status,
        "task_id": bundle.task_id,
        "focused_plan_candidate_id": result.candidate.focused_plan_candidate_id,
        "focused_plan_compilation_id": bundle.focused_plan_compilation_id,
        "plan_id": result.plan.plan_id,
        "current_registry_verified": True,
        "can_execute": result.manifest.can_execute,
        "full_scope_claim": result.manifest.full_scope_claim,
        "omitted_scope_must_remain_visible": (result.manifest.omitted_scope_must_remain_visible),
        "coverage_budget": result.candidate.to_dict()["coverage_budget"],
        "e2n_scope_seed": manifest["e2n_scope_seed"],
        "candidate_artifact": bundle.candidate_artifact,
        "review_receipt_artifact": bundle.review_receipt_artifact,
        "researcher_decision_artifact": bundle.researcher_decision_artifact,
        "plan_artifact": bundle.plan_artifact,
        "persisted_plan_artifact": bundle.persisted_plan_artifact,
        "manifest_artifact": bundle.manifest_artifact,
        "registry_snapshot_artifact": bundle.registry_snapshot_artifact,
        "artifact_index_artifact": bundle.artifact_index_artifact,
        "instructions": (
            "This READY plan is only the approved execution focus, not the full "
            "ResearchTask scope. Preserve every UNCOVERED e2n_scope_seed item. "
            "Use the dedicated E2n adapter before proposing a delivery-scope "
            "contract; do not translate the seed manually."
        ),
    }


def _delivery_scope_proposal_contract(
    graph: ResearchQuestionGraph,
) -> dict[str, Any]:
    schema_path = (
        resource_root()
        / "schemas"
        / "research_task_delivery_scope_proposal.schema.json"
    )
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Cannot load the packaged delivery-scope proposal schema") from error
    if not isinstance(schema, dict):
        raise TypeError("The packaged delivery-scope proposal schema is not an object")
    return {
        "json_schema": schema,
        "eligible_question_node_ids": [node.node_id for node in graph.nodes],
        "authoring_instructions": (
            "Use one scope item for every eligible question_node_id. Use the exact "
            "root plan ID returned after persisting the reviewed ResearchPlanGraph."
        ),
    }


def _research_task_report_contract() -> dict[str, Any]:
    schema_path = (
        resource_root() / "schemas" / "research_task_report.schema.json"
    )
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResearchTaskReportWritingInputError(
            "Cannot load the packaged ResearchTask report schema"
        ) from error
    if not isinstance(schema, dict):
        raise ResearchTaskReportWritingInputError(
            "Packaged ResearchTask report schema is not an object"
        )
    canonical_schema_id = schema.get("$id")
    if not isinstance(canonical_schema_id, str):
        raise ResearchTaskReportWritingInputError(
            "Packaged ResearchTask report schema lacks canonical identity"
        )
    required = schema.get("required")
    if not isinstance(required, list) or "report_id" not in required:
        raise ResearchTaskReportWritingInputError(
            "Packaged ResearchTask report schema lacks report_id identity"
        )
    schema["required"] = [field for field in required if field != "report_id"]
    schema.pop("$id")
    return {
        "json_schema": schema,
        "host_computed_fields": ["report_id"],
        "canonical_output_schema_id": canonical_schema_id,
        "authoring_instructions": (
            "Copy all source and coverage identity fields from writing_packet. "
            "Use only catalog IDs authorized for every stated scope. Include all "
            "11 body sections in the fixed order and trace every numeric token and "
            "citation. report_id may be omitted; the Host computes its canonical "
            "identity. If supplied, it must exactly match that computation."
        ),
    }


def _bind_research_task_report_id(report: Mapping[str, Any]) -> dict[str, Any]:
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


def _compact_e2p_terminal_result(
    *,
    workflow: ResearchTaskReportWorkflow,
    result: Mapping[str, Any],
) -> dict[str, Any]:
    manifest_value = result.get("research_task_report_manifest")
    if not isinstance(manifest_value, Mapping):
        raise ResearchTaskReportWorkflowError("E2p terminal result is missing its manifest")
    manifest = dict(manifest_value)
    task_id = str(manifest["task_id"])
    workflow_id = str(manifest["workflow_id"])
    result_id = str(manifest["result_id"])
    final_directory = workflow.store.workflow_directory(task_id, workflow_id) / "final" / result_id
    manifest_artifact = workflow.store.reference(
        final_directory / "research_task_report_manifest.json",
        artifact_type="research_task_report_manifest",
    )
    artifact_index_artifact = workflow.store.reference(
        final_directory / "artifact_index.json",
        artifact_type="research_task_report_artifact_index",
    )
    approved = manifest["status"] == "FULL_RESEARCH_TASK_REPORT_APPROVED"
    return {
        "status": manifest["status"],
        "task_id": task_id,
        "workflow_id": workflow_id,
        "result_id": result_id,
        "body_status": manifest["body_status"],
        "proposal_report_id": manifest["proposal_report_id"],
        "final_report_id": manifest["final_report_id"],
        "source_report_writing_packet_id": manifest["source_report_writing_packet_id"],
        "reviewer_action": manifest["reviewer_action"],
        "researcher_action": manifest["researcher_action"],
        "permissions": manifest["permissions"],
        "run_state": result["run_state"],
        "report_json_artifact": manifest["report_json_artifact"],
        "report_markdown_artifact": manifest["report_markdown_artifact"],
        "final_semantic_check_artifact": manifest["final_semantic_check_artifact"],
        "manifest_artifact": manifest_artifact,
        "artifact_index_artifact": artifact_index_artifact,
        "instructions": (
            "This approved report may enter E2q with this exact workflow_id and result_id. "
            if approved
            else "This E2p workflow is BLOCKED and cannot enter E2q as an approved report. "
        )
        + (
            "E2p never completes the ResearchTask, validates a hypothesis, or "
            "authorizes causal or clinical claims. E2q must independently reverify "
            "the current matrix, report, event chain, and all Artifact Indexes."
        ),
    }


def _safe_task_completion_error_message(error: Exception, runs_root: Path) -> str:
    return str(error).replace(f"{runs_root}{os.sep}", "")


def _host_executor_assertion_identity(
    executor_assertion: Mapping[str, Any],
) -> str:
    required = {
        "model_provider_label",
        "model_name_label",
        "host_client_label",
    }
    if set(executor_assertion) != required:
        raise EvidenceEntryHostBridgeError("Host reviewer assertion has invalid fields")
    try:
        return model_executor_identity(
            model_provider_label=str(executor_assertion["model_provider_label"]),
            model_name_label=str(executor_assertion["model_name_label"]),
            host_client_label=str(executor_assertion["host_client_label"]),
        )
    except ModelActionHandoffError as error:
        raise EvidenceEntryHostBridgeError(str(error)) from error


def _e2m_source_summary(source: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if source is None:
        return None
    return {
        "workflow_id": source["workflow_id"],
        "assembly_id": source["assembly_id"],
        "status": source["status"],
        "manifest_artifact": source["manifest_artifact"],
        "source_ledger_snapshot_id": source["source_ledger_snapshot_id"],
        "source_record_count": len(source["source_record_ids"]),
    }


def _artifact_store() -> EvidenceArtifactStore:
    return EvidenceArtifactStore(_runs_root())


def _runs_root() -> Path:
    configured_root = Path(os.getenv("PCA_RUNS_ROOT", "runs")).expanduser()
    return configured_root if configured_root.is_absolute() else Path.cwd() / configured_root


def _validate_research_plan_payload(payload: Mapping[str, Any]) -> None:
    """Fail closed if an in-memory plan preview violates the existing contract."""

    schema_path = (
        resource_root() / "schemas" / "research_plan_graph.schema.json"
    )
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise RuntimeError(
            "Blocked ResearchPlanGraph preview failed contract validation"
        ) from error


def _user_full_text_root() -> Path:
    configured_root = Path(os.getenv("PCA_USER_FULL_TEXT_ROOT", "inputs/full_text")).expanduser()
    return configured_root if configured_root.is_absolute() else Path.cwd() / configured_root


def _validate_e2q_report_binding(
    *,
    confirm_no_approved_e2p_report: bool,
    report_workflow_id: str | None,
    report_result_id: str | None,
) -> None:
    has_workflow = report_workflow_id is not None
    has_result = report_result_id is not None
    if has_workflow != has_result:
        raise ValueError("E2q report workflow and result identities must be supplied together")
    if has_workflow == confirm_no_approved_e2p_report:
        raise ValueError(
            "E2q requires either one exact approved E2p report identity pair or "
            "an explicit confirmation that no approved E2p report is bound"
        )


def _method_material_cache_root() -> Path:
    configured = os.getenv("PCA_METHOD_CACHE_ROOT")
    if configured:
        configured_root = Path(configured).expanduser()
        return configured_root if configured_root.is_absolute() else Path.cwd() / configured_root
    xdg_cache = os.getenv("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "pca-research-agent" / "method-materials"


def _request(text: str, input_mode: str, context: str) -> DispatchRequest:
    try:
        mode = InputMode(input_mode)
        conversation_context = ConversationContext(context)
    except ValueError as error:
        raise ValueError("Invalid host-bridge request: input_mode allowed values: "
                         f"{[item.value for item in InputMode]}; context allowed values: "
                         f"{[item.value for item in ConversationContext]}") from error
    try:
        return DispatchRequest(raw_text=text, input_mode=mode, context=conversation_context)
    except ValueError as error:
        raise ValueError("Invalid host-bridge request: text must be a non-empty string") from error


def _host_payload_sha256(payload: Mapping[str, Any]) -> str:
    content = canonical_json_bytes(
        payload,
        error_type=E2nHostBridgeError,
        error_message="Cannot canonicalize Host stage payload",
    )
    return hashlib.sha256(content).hexdigest()


def _blocked_result(dispatch: Any) -> dict[str, Any] | None:
    if dispatch.status not in {
        DispatchStatus.OUT_OF_SCOPE,
        DispatchStatus.NEEDS_CLARIFICATION,
    }:
        return None
    return {
        "status": "HOST_BRIDGE_BLOCKED",
        "dispatch": dispatch.to_dict(),
    }


def _required_mapping_string(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Capability selection {field} must be a non-empty string; "
                         "required keys: [node_id, capability_id, version]")
    return value.strip()


def _require_mapping(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("baseline Artifact must be an object")
    return value


def _pop_required_string(payload: dict[str, Any], field: str) -> str:
    value = payload.pop(field, None)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Candidate request {field} is required")
    return value.strip()


def _required_string_tuple(value: object, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise TypeError(f"Candidate request {field} must be a non-empty array")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"Candidate request {field} must contain non-empty strings")
    return tuple(item.strip() for item in value)
