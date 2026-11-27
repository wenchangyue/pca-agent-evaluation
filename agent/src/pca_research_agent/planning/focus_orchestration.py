"""Recoverable OpenAI selection and independent review for one focused plan."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.execution_constraints import (
    execution_constraint_block_message,
    requires_dataset_passport_verification,
)
from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionInFlightUnknownError,
    OpenAIDecompositionOrchestrationError,
    _FileLock,
    _ResumableStageClient,
)
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.planning.focus import (
    FocusedExecutionDecisionAction,
    FocusedPlanCompiler,
    FocusedPlanError,
    FocusedPlanReviewer,
    focused_plan_runtime_blocking_execution_constraints,
    focused_plan_runtime_eligible_selections,
    research_question_graph_from_payload,
    scientific_review_from_payload,
)
from pca_research_agent.planning.focus_prompts import (
    focused_plan_review_provider_input_payload,
    focused_plan_selection_provider_input_payload,
    focused_plan_selection_request_payload,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStoreError,
    FocusedPlanEntryStore,
)
from pca_research_agent.providers import (
    OpenAIFocusedPlanReviewClient,
    OpenAIFocusedPlanSelectionClient,
    OpenAIProviderCallError,
    OpenAIProviderConfig,
    OpenAIProviderConfigurationError,
    ProviderCallStoreError,
)
from pca_research_agent.review.models import ScientificReviewStatus

_SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_ATTEMPT_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MARKER_DIRECTORY = "focused_plan_orchestrations"
_STAGES = ("focused_plan_selection", "focused_plan_scientific_review")

ClientFactory = Callable[..., Any]


class OpenAIFocusedPlanOrchestrationError(RuntimeError):
    """Raised when focused orchestration identity or artifacts are untrusted."""


class OpenAIFocusedPlanOrchestrator:
    """Run or resume Provider selection and its independent focused review."""

    def __init__(
        self,
        *,
        runs_root: Path,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        selection_client_factory: ClientFactory = OpenAIFocusedPlanSelectionClient,
        review_client_factory: ClientFactory = OpenAIFocusedPlanReviewClient,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )
        self._selection_client_factory = selection_client_factory
        self._review_client_factory = review_client_factory

    def run(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
        attempt_label: str,
        config: OpenAIProviderConfig,
    ) -> dict[str, Any]:
        """Run one idempotent attempt; a paid retry needs a new attempt label."""

        _validate_identity(task_id, attempt_label)
        try:
            bundle = TaskDecompositionBundleStore(self._runs_root).load(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
            )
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
            execution_constraints = (
                focused_plan_runtime_blocking_execution_constraints(
                    retrieval,
                    source_graph.intent,
                    self._workflow_registry,
                    capability_registry=self._capability_registry,
                )
            )
        except (
            FocusedPlanError,
            TaskDecompositionBundleStoreError,
        ) as error:
            raise OpenAIFocusedPlanOrchestrationError(
                "Focused orchestration source bundle cannot be verified"
            ) from error
        if execution_constraints:
            result = {
                "schema_version": "1.0.0",
                "status": (
                    "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS"
                ),
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "source_retrieval_id": retrieval.retrieval_id,
                "capability_retrieval": retrieval.to_dict(),
                "disposition": "REVIEW_REQUIRED",
                "execution_constraints": list(execution_constraints),
                "instructions": (
                    execution_constraint_block_message(execution_constraints)
                    + " No Provider call ran and no focused candidate was created."
                ),
            }
            if requires_dataset_passport_verification(execution_constraints):
                result["dataset_audit_verification_status"] = "NOT_IMPLEMENTED"
            return result
        if not runtime_eligible:
            result = {
                "schema_version": "1.0.0",
                "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_NOT_READY",
                "task_id": task_id,
                "decomposition_bundle_id": decomposition_bundle_id,
                "source_retrieval_id": retrieval.retrieval_id,
                "capability_retrieval": retrieval.to_dict(),
                "instructions": (
                    "No exact applicable analysis Runtime Capability is available. "
                    "No Provider call ran."
                ),
            }
            return result
        orchestration_id = _orchestration_id(
            task_id=task_id,
            decomposition_bundle_id=decomposition_bundle_id,
            attempt_label=attempt_label,
            config=config,
            bundle_artifact=bundle.artifact_index_artifact,
            retrieval=retrieval.to_dict(),
            runtime_eligible=runtime_eligible,
        )
        call_ids = {
            stage: _stage_call_id(orchestration_id, stage) for stage in _STAGES
        }
        with _FileLock(self._lock_path(task_id, orchestration_id)):
            result = self._run_locked(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                attempt_label=attempt_label,
                orchestration_id=orchestration_id,
                call_ids=call_ids,
                config=config,
                source_graph=source_graph,
                source_review=source_review,
                retrieval=retrieval,
                runtime_eligible=runtime_eligible,
            )
        return {
            "task_id": task_id,
            "decomposition_bundle_id": decomposition_bundle_id,
            **result,
        }

    def _run_locked(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
        attempt_label: str,
        orchestration_id: str,
        call_ids: Mapping[str, str],
        config: OpenAIProviderConfig,
        source_graph: Any,
        source_review: Any,
        retrieval: Any,
        runtime_eligible: tuple[dict[str, str], ...],
    ) -> dict[str, Any]:
        stage_clients: dict[str, _ResumableStageClient] = {}
        selection_client = _ResumableFocusedSelectionClient(
            task_id=task_id,
            call_id=call_ids["focused_plan_selection"],
            runs_root=self._runs_root,
            config=config,
            factory=self._selection_client_factory,
            marker_directory=_MARKER_DIRECTORY,
        )
        stage_clients["focused_plan_selection"] = selection_client
        try:
            selection_request = focused_plan_selection_request_payload(
                source_graph.to_dict(),
                source_review.to_dict(),
                retrieval.to_dict(),
                runtime_eligible,
            )
            selection_output = selection_client.select_focused_plan(
                selection_request
            )
        except OpenAIProviderConfigurationError as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "focused_plan_selection",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CONFIGURATION_ERROR",
                error,
                stage_clients,
            )
        except OpenAIProviderCallError as error:
            return self._provider_call_failure(
                orchestration_id,
                attempt_label,
                "focused_plan_selection",
                error,
                stage_clients,
            )
        except OpenAIDecompositionInFlightUnknownError as error:
            return self._inflight_unknown_failure(
                orchestration_id,
                attempt_label,
                "focused_plan_selection",
                error,
                stage_clients,
            )
        except (
            OpenAIDecompositionOrchestrationError,
            OpenAIFocusedPlanOrchestrationError,
            ProviderCallStoreError,
            TypeError,
            ValueError,
        ) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "focused_plan_selection",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
                error,
                stage_clients,
            )

        try:
            candidate = FocusedPlanCompiler(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).propose(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                source_graph=source_graph,
                source_review=source_review,
                selections=_focused_selections(selection_output),
                proposed_by=f"OpenAI:{config.model}",
                proposal_reason=_required_string(
                    selection_output,
                    "proposal_reason",
                ),
                proposal_provider_call_id=(
                    selection_client.required_receipt().call_id
                ),
            )
            candidate_bundle = FocusedPlanEntryStore(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).persist_candidate(candidate)
        except (
            FocusedPlanError,
            FocusedPlanCompilationStoreError,
            OpenAIDecompositionOrchestrationError,
        ) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "focused_plan_selection",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CANDIDATE_REJECTED",
                error,
                stage_clients,
            )

        review_client = _ResumableFocusedReviewClient(
            task_id=task_id,
            call_id=call_ids["focused_plan_scientific_review"],
            runs_root=self._runs_root,
            config=config,
            factory=self._review_client_factory,
            marker_directory=_MARKER_DIRECTORY,
        )
        stage_clients["focused_plan_scientific_review"] = review_client
        try:
            model_request = FocusedPlanReviewer.build_model_request(candidate)
            review_output = review_client.review_question_graph(model_request)
        except OpenAIProviderConfigurationError as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "focused_plan_scientific_review",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CONFIGURATION_ERROR",
                error,
                stage_clients,
            )
        except OpenAIProviderCallError as error:
            return self._provider_call_failure(
                orchestration_id,
                attempt_label,
                "focused_plan_scientific_review",
                error,
                stage_clients,
            )
        except OpenAIDecompositionInFlightUnknownError as error:
            return self._inflight_unknown_failure(
                orchestration_id,
                attempt_label,
                "focused_plan_scientific_review",
                error,
                stage_clients,
            )
        except (
            OpenAIDecompositionOrchestrationError,
            OpenAIFocusedPlanOrchestrationError,
            ProviderCallStoreError,
            TypeError,
            ValueError,
        ) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "focused_plan_scientific_review",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
                error,
                stage_clients,
            )

        try:
            review_receipt = FocusedPlanReviewer(
                _StaticReviewClient(review_output)
            ).review(
                candidate,
                review_provider_call_id=review_client.required_receipt().call_id,
            )
        except (
            FocusedPlanError,
            OpenAIDecompositionOrchestrationError,
            TypeError,
            ValueError,
        ) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "focused_plan_scientific_review",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CANDIDATE_REJECTED",
                error,
                stage_clients,
            )
        review = review_receipt.scientific_review
        if (
            review.status is not ScientificReviewStatus.APPROVED
            or not review.can_proceed_to_capability_retrieval
        ):
            return {
                **self._base_result(
                    orchestration_id,
                    attempt_label,
                    "focused_plan_scientific_review",
                    stage_clients,
                ),
                "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_REVIEW_REQUIRES_ACTION",
                "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
                "candidate_artifact": candidate_bundle.candidate_artifact,
                "scientific_review": review.to_dict(),
                "instructions": (
                    "The independent review did not approve execution. A new paid "
                    "attempt requires a different attempt_label."
                ),
            }
        try:
            review_bundle = FocusedPlanEntryStore(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).persist_review(
                candidate=candidate,
                review_receipt=review_receipt,
            )
        except FocusedPlanCompilationStoreError as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "review_persistence",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
                error,
                stage_clients,
            )
        required_experimental = sorted(
            f"{item.capability_id}@{item.version}"
            for item in candidate.selections
            if item.maturity == "EXPERIMENTAL"
        )
        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                "completed",
                stage_clients,
            ),
            "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED",
            "decomposition_bundle_id": decomposition_bundle_id,
            "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
            "focused_plan_review_receipt_id": (
                review_receipt.focused_plan_review_receipt_id
            ),
            "candidate_artifact": candidate_bundle.candidate_artifact,
            "candidate_index_artifact": candidate_bundle.artifact_index_artifact,
            "review_receipt_artifact": review_bundle.review_receipt_artifact,
            "review_index_artifact": review_bundle.artifact_index_artifact,
            "scientific_review": review.to_dict(),
            "researcher_decision_contract": {
                "action": (
                    FocusedExecutionDecisionAction.APPROVE_FOCUSED_EXECUTION.value
                ),
                "required_true_attestations": [
                    "reviewed_all_node_exclusions",
                    "reviewed_all_capability_class_gaps",
                    "reviewed_all_dependency_omissions",
                    "confirms_full_scope_claim_false",
                    "confirms_omitted_scope_remains_uncompleted",
                ],
                "required_experimental_capabilities": required_experimental,
            },
            "instructions": (
                "Both Provider stages are verified and persisted. An independent "
                "researcher must still inspect every omission before confirming "
                "focused execution."
            ),
        }

    def _lock_path(self, task_id: str, orchestration_id: str) -> Path:
        task_root = self._runs_root / task_id
        if task_root.is_symlink() or not task_root.is_dir():
            raise OpenAIFocusedPlanOrchestrationError(
                "Focused orchestration task root is not a safe directory"
            )
        root = task_root / _MARKER_DIRECTORY
        if root.exists() and (root.is_symlink() or not root.is_dir()):
            raise OpenAIFocusedPlanOrchestrationError(
                "Focused orchestration root is not a safe directory"
            )
        root.mkdir(exist_ok=True, mode=0o700)
        os.chmod(root, 0o700)
        return root / f".{orchestration_id}.lock"

    def _provider_call_failure(
        self,
        orchestration_id: str,
        attempt_label: str,
        stage: str,
        error: OpenAIProviderCallError,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                stage,
                stage_clients,
            ),
            "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_PROVIDER_CALL_FAILED",
            "call_id": error.call_id,
            "receipt_path": error.receipt_path,
            "error": str(error),
            "instructions": (
                "This failed receipt will not be called again under the same "
                "attempt. Use a new attempt_label only for an intentional retry."
            ),
        }

    def _inflight_unknown_failure(
        self,
        orchestration_id: str,
        attempt_label: str,
        stage: str,
        error: OpenAIDecompositionInFlightUnknownError,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                stage,
                stage_clients,
            ),
            "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_INFLIGHT_UNKNOWN",
            "error": str(error),
            "instructions": (
                "Do not call this stage again under the same attempt. Reconcile "
                "Provider status before accepting a possible new paid attempt."
            ),
        }

    def _failure(
        self,
        orchestration_id: str,
        attempt_label: str,
        stage: str,
        status: str,
        error: Exception,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                stage,
                stage_clients,
            ),
            "status": status,
            "error": str(error),
            "instructions": "No later Provider stage ran; repair this stage first.",
        }

    @staticmethod
    def _base_result(
        orchestration_id: str,
        attempt_label: str,
        stopped_after: str,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "orchestration_id": orchestration_id,
            "attempt_label": attempt_label,
            "stopped_after": stopped_after,
            "resumed_stages": [
                stage for stage, client in stage_clients.items() if client.resumed
            ],
            "provider_calls": {
                stage: client.last_receipt.to_dict()
                for stage, client in stage_clients.items()
                if client.last_receipt is not None
            },
        }


class _StaticReviewClient:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = dict(payload)

    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        del payload
        return self._payload


class _ResumableFocusedSelectionClient(_ResumableStageClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(operation="focused_plan_selection", **kwargs)

    def select_focused_plan(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        graph = payload.get("research_question_graph")
        review = payload.get("scientific_review")
        retrieval = payload.get("capability_retrieval")
        runtime_eligible = payload.get("runtime_eligible_selections")
        if (
            not isinstance(graph, Mapping)
            or not isinstance(review, Mapping)
            or not isinstance(retrieval, Mapping)
            or not isinstance(runtime_eligible, list)
        ):
            raise OpenAIFocusedPlanOrchestrationError(
                "Focused selection orchestration input is invalid"
            )
        expected = focused_plan_selection_provider_input_payload(
            graph, review, retrieval, runtime_eligible
        )
        return self._resume_or_call(
            expected_input=expected,
            invoke=lambda client: client.select_focused_plan(payload),
        )


class _ResumableFocusedReviewClient(_ResumableStageClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(operation="focused_plan_scientific_review", **kwargs)

    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        graph = payload.get("research_question_graph")
        provenance = payload.get("focus_provenance")
        if not isinstance(graph, Mapping) or not isinstance(provenance, Mapping):
            raise OpenAIFocusedPlanOrchestrationError(
                "Focused review orchestration input is invalid"
            )
        try:
            expected = focused_plan_review_provider_input_payload(graph, provenance)
        except (TypeError, ValueError) as error:
            raise OpenAIFocusedPlanOrchestrationError(
                "Focused review Provider input is invalid"
            ) from error
        return self._resume_or_call(
            expected_input=expected,
            invoke=lambda client: client.review_question_graph(payload),
        )


def _focused_selections(payload: Mapping[str, Any]) -> tuple[Any, ...]:
    from pca_research_agent.planning.focus import FocusCapabilitySelection

    value = payload.get("selections")
    if not isinstance(value, list) or not value:
        raise FocusedPlanError("Focused selections must be a non-empty array")
    required = {"node_id", "capability_id", "version", "focus_reason"}
    result = []
    for item in value:
        if not isinstance(item, Mapping) or set(item) != required:
            raise FocusedPlanError("Focused selection fields are invalid")
        result.append(
            FocusCapabilitySelection(
                node_id=_required_string(item, "node_id"),
                capability_id=_required_string(item, "capability_id"),
                version=_required_string(item, "version"),
                focus_reason=_required_string(item, "focus_reason"),
            )
        )
    return tuple(result)


def _required_string(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise FocusedPlanError(f"Focused-plan field is required: {field}")
    return value.strip()


def _validate_identity(task_id: str, attempt_label: str) -> None:
    if not _SAFE_TASK_ID.fullmatch(task_id):
        raise OpenAIFocusedPlanOrchestrationError("Invalid focused task_id")
    if not _SAFE_ATTEMPT_LABEL.fullmatch(attempt_label):
        raise OpenAIFocusedPlanOrchestrationError("Invalid focused attempt_label")


def _orchestration_id(
    *,
    task_id: str,
    decomposition_bundle_id: str,
    attempt_label: str,
    config: OpenAIProviderConfig,
    bundle_artifact: Mapping[str, Any],
    retrieval: Mapping[str, Any],
    runtime_eligible: tuple[dict[str, str], ...],
) -> str:
    payload = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "decomposition_bundle_id": decomposition_bundle_id,
        "attempt_label": attempt_label,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "max_output_tokens": config.max_output_tokens,
        "bundle_artifact": dict(bundle_artifact),
        "capability_retrieval": dict(retrieval),
        "runtime_eligible_selections": list(runtime_eligible),
    }
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()[:20]
    return f"focused_plan_orchestration_{digest}"


def _stage_call_id(orchestration_id: str, stage: str) -> str:
    digest = hashlib.sha256(f"{orchestration_id}:{stage}".encode()).hexdigest()[:24]
    return f"provider_call_{digest}"


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
