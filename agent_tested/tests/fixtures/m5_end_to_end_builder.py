"""Deterministic, no-network fixtures for the M5 product-spine system test.

The builder uses production Stores, schemas and workflow validators. Its only
analysis input is a visibly synthetic local CSV. It never creates a
DatasetPassport-shaped object and cannot satisfy production public-data
admission.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistration,
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.analysis.review import REVIEW_DIMENSIONS
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.coordinator import (
    ResearchTaskControlStore,
    ResearchTaskCoordinator,
)
from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.planning.focus import (
    FocusCapabilitySelection,
    FocusedPlanCompiler,
    FocusedPlanReviewer,
    research_question_graph_from_payload,
    scientific_review_from_payload,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanEntryStore,
)
from pca_research_agent.providers import OpenAIProviderConfig
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.review.service import ScientificReviewer
from pca_research_agent.runtime.store_primitives import canonical_json_bytes, write_private
from pca_research_agent.task_completion.report_validation import research_task_report_id
from tests.fixtures.non_recipe_registry import legacy_registries

FIXED_NOW = datetime(2036, 1, 2, 12, 0, tzinfo=UTC)
TASK_ID = "m5-system-tp53-pfs"
REQUEST_TEXT = "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
RESEARCHER_ID = "m5-system-researcher"
PROPOSER = {
    "model_provider_label": "OpenAI-Test-Adapter",
    "model_name_label": "deterministic-proposer-v1",
    "host_client_label": "M5-System-Test",
}
REVIEWER = {
    "model_provider_label": "Anthropic-Test-Adapter",
    "model_name_label": "deterministic-reviewer-v1",
    "host_client_label": "M5-System-Test",
}


class DeterministicTickingClock:
    """Return reproducible, strictly increasing timestamps for ordering gates."""

    def __init__(self, start: datetime = FIXED_NOW) -> None:
        self._current = start - timedelta(microseconds=1)

    def __call__(self) -> datetime:
        self._current += timedelta(microseconds=1)
        return self._current


class _ApprovingScientificReviewClient:
    """Return a complete deterministic review for graph and focused-plan gates."""

    def review_question_graph(self, payload: dict[str, Any]) -> dict[str, Any]:
        graph = payload["research_question_graph"]
        return {
            "overall_recommendation": "APPROVE",
            "dimension_results": [
                {
                    "dimension": dimension,
                    "verdict": "PASS",
                    "rationale": f"{dimension} passed in the deterministic system fixture.",
                    "affected_node_ids": [],
                }
                for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
            ],
            "node_reviews": [
                {
                    "node_id": node["node_id"],
                    "verdict": "KEEP",
                    "rationale": "The node remains inside the reviewed synthetic scope.",
                    "revised_question": None,
                }
                for node in graph["nodes"]
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": ["Deterministic system-test review; no scientific claim."],
            "revision_instructions": [],
            "summary": "The deterministic synthetic scope is approved for orchestration tests.",
        }


class DeterministicDecompositionAdapter:
    def __init__(self, *, runs_root: Path, registry_path: Path) -> None:
        self._runs_root = runs_root
        self._registry_path = registry_path

    def run(
        self,
        *,
        request: Any,
        dispatch: Any,
        task_id: str,
        attempt_label: str,
        config: OpenAIProviderConfig,
    ) -> dict[str, Any]:
        del attempt_label, config
        graph = ScientificDecomposer(registry_path=self._registry_path).decompose(
            request,
            dispatch,
        )
        review = ScientificReviewer(_ApprovingScientificReviewClient()).review(graph)
        bundle = TaskDecompositionBundleStore(self._runs_root).persist(
            task_id=task_id,
            intent=graph.intent,
            question_graph=graph,
            scientific_review=review,
            source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
        )
        return {
            "status": "OPENAI_DECOMPOSITION_COMPLETED",
            "decomposition_bundle": {
                "decomposition_bundle_id": bundle.decomposition_bundle_id,
            },
        }


class DeterministicFocusedPlanAdapter:
    def __init__(
        self,
        *,
        runs_root: Path,
        capability_registry: CapabilityRegistry,
        workflow_registry: Any,
    ) -> None:
        self._runs_root = runs_root
        self._capability_registry = capability_registry
        self._workflow_registry = workflow_registry
        self.candidate: Any | None = None

    def run(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
        attempt_label: str,
        config: OpenAIProviderConfig,
    ) -> dict[str, Any]:
        del attempt_label, config
        source = TaskDecompositionBundleStore(self._runs_root).load(
            task_id=task_id,
            decomposition_bundle_id=decomposition_bundle_id,
        )
        graph = research_question_graph_from_payload(source.question_graph)
        review = scientific_review_from_payload(source.scientific_review)
        node = next(
            item
            for item in graph.nodes
            if item.node_id == "single_gene_or_protein__clinical_association"
        )
        compiler = FocusedPlanCompiler(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        candidate = compiler.propose(
            task_id=task_id,
            decomposition_bundle_id=decomposition_bundle_id,
            source_graph=graph,
            source_review=review,
            selections=(
                FocusCapabilitySelection(
                    node_id=node.node_id,
                    capability_id="pca.survival.tp53_pfs",
                    version="0.1.0",
                    focus_reason=("One synthetic local workflow tests orchestration only."),
                ),
            ),
            proposed_by="m5-system-focus-proposer",
            proposal_reason=("Select one locally executable node while preserving every omission."),
        )
        focused_review = FocusedPlanReviewer(_ApprovingScientificReviewClient()).review(candidate)
        store = FocusedPlanEntryStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        store.persist_candidate(candidate)
        stored_review = store.persist_review(
            candidate=candidate,
            review_receipt=focused_review,
        )
        self.candidate = candidate
        return {
            "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED",
            "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
            "focused_plan_review_receipt_id": (stored_review.focused_plan_review_receipt_id),
        }


class DeterministicLocalAnalysisWorkflow:
    """Write one synthetic stage bundle accepted by the production review gate."""

    def run(
        self,
        *,
        task_id: str,
        runs_root: Path,
        plan_context: dict[str, str],
    ) -> dict[str, Any]:
        digest = hashlib.sha256(
            f"{task_id}|{plan_context['work_node_id']}|synthetic".encode()
        ).hexdigest()[:16]
        analysis_id = f"analysis_{digest}"
        bundle = runs_root / task_id / "analyses" / analysis_id
        inputs = bundle / "inputs"
        inputs.mkdir(parents=True, mode=0o700)
        for directory in (runs_root / task_id, runs_root / task_id / "analyses", bundle, inputs):
            os.chmod(directory, 0o700)
        data = b"synthetic_sample_id,synthetic_value\nTEST-001,1\n"
        data_path = inputs / "synthetic_local_fixture.csv"
        write_private(data_path, data)
        stage = {
            "task_id": task_id,
            "analysis_id": analysis_id,
            "workflow_id": plan_context["capability_id"],
            "workflow_version": plan_context["capability_version"],
            "status": "SCIENTIFIC_REVIEW_REQUIRED",
            "plan_context": plan_context,
            "artifacts": [
                {
                    "artifact_type": "synthetic_local_test_fixture",
                    "relative_path": data_path.relative_to(runs_root).as_posix(),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "byte_size": len(data),
                    "media_type": "text/csv",
                }
            ],
        }
        write_private(
            bundle / "stage_manifest.json",
            canonical_json_bytes(
                stage,
                error_type=AssertionError,
                error_message="Cannot serialize deterministic analysis stage",
            ),
        )
        return stage


class DeterministicWorkflowRegistry:
    """Keep production identities while replacing one factory inside tests only."""

    def __init__(self, base: AnalysisWorkflowRegistry) -> None:
        registrations = []
        for name in base.cli_names():
            registration = base.by_cli_name(name)
            if registration.capability_id == "pca.survival.tp53_pfs":
                registration = replace(
                    registration,
                    factory=DeterministicLocalAnalysisWorkflow,
                )
            registrations.append(registration)
        self._registrations = tuple(registrations)

    def cli_names(self) -> tuple[str, ...]:
        return tuple(item.cli_name for item in self._registrations)

    def by_cli_name(self, cli_name: str) -> AnalysisWorkflowRegistration:
        return self._find("cli_name", cli_name)

    def by_capability(
        self,
        capability_id: str,
        capability_version: str,
    ) -> AnalysisWorkflowRegistration:
        matches = [
            item
            for item in self._registrations
            if item.capability_id == capability_id and item.capability_version == capability_version
        ]
        if len(matches) != 1:
            raise AnalysisWorkflowRegistryError("No unique deterministic system-test workflow")
        return matches[0]

    def _find(self, field: str, value: str) -> AnalysisWorkflowRegistration:
        matches = [item for item in self._registrations if getattr(item, field) == value]
        if len(matches) != 1:
            raise AnalysisWorkflowRegistryError("No unique deterministic system-test workflow")
        return matches[0]


@dataclass(slots=True)
class M5SystemHarness:
    root: Path
    coordinator: ResearchTaskCoordinator
    capability_registry: CapabilityRegistry
    workflow_registry: DeterministicWorkflowRegistry
    focused_adapter: DeterministicFocusedPlanAdapter
    task_id: str = TASK_ID
    request_text: str = REQUEST_TEXT

    def focused_researcher_decision(self) -> dict[str, Any]:
        if self.focused_adapter.candidate is None:
            raise AssertionError("Focused candidate is not available")
        experimental = sorted(
            f"{item.capability_id}@{item.version}"
            for item in self.focused_adapter.candidate.selections
            if item.maturity == "EXPERIMENTAL"
        )
        return {
            "action": "APPROVE_FOCUSED_EXECUTION",
            "researcher_id": RESEARCHER_ID,
            "decision_reason": "Approve the exact synthetic limited execution.",
            "reviewed_all_node_exclusions": True,
            "reviewed_all_capability_class_gaps": True,
            "reviewed_all_dependency_omissions": True,
            "confirms_full_scope_claim_false": True,
            "confirms_omitted_scope_remains_uncompleted": True,
            "approved_experimental_capabilities": experimental,
        }


def build_m5_system_harness(root: Path) -> M5SystemHarness:
    clock = DeterministicTickingClock()
    capability_registry, base_workflow_registry = legacy_registries(root, synthetic=True)
    workflow_registry = DeterministicWorkflowRegistry(base_workflow_registry)
    focused_adapter = DeterministicFocusedPlanAdapter(
        runs_root=root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )
    coordinator = ResearchTaskCoordinator(
        root,
        control_store=ResearchTaskControlStore(root, now=clock),
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,  # type: ignore[arg-type]
        focused_compilation_store=FocusedPlanCompilationStore(
            root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,  # type: ignore[arg-type]
            now=clock,
        ),
        registry_path=capability_registry.playbook_registry_path,
        decomposition_orchestrator_factory=lambda **kwargs: DeterministicDecompositionAdapter(
            **kwargs
        ),
        focused_orchestrator_factory=lambda **_: focused_adapter,
        now=clock,
    )
    return M5SystemHarness(
        root=root,
        coordinator=coordinator,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        focused_adapter=focused_adapter,
    )


def delivery_scope_authoring(prepared: dict[str, Any]) -> dict[str, Any]:
    scope_items = []
    delivery_items = []
    for position, seed in enumerate(prepared["context_packet"]["source_questions"], start=1):
        locked = seed["locked_scope"]
        node_id = str(locked["source_question_node_id"])
        covered = locked["coverage_state"] == "COVERED_BY_FOCUS"
        delivery_key = f"scope_delivery_{position}"
        record_type = "ANALYSIS_RESULT" if covered else "UNANSWERED"
        producer_type = "WORK_NODE_COMPLETION" if covered else "CERTAINTY_WORKFLOW"
        scope_items.append(
            {
                "question_node_id": node_id,
                "required_delivery_keys": [delivery_key],
                "expected_record_bindings": [
                    {
                        "claim_record_type": record_type,
                        "producer_type": producer_type,
                        "question_node_id": node_id,
                        "required_min_count": 1,
                        "join_fields": ["question_node_id"],
                    }
                ],
                "researcher_confirmation_required": False,
            }
        )
        delivery_items.append(
            {
                "delivery_key": delivery_key,
                "delivery_type": (
                    "ANALYSIS_RESULT_SET" if covered else "LIMITATIONS_AND_UNANSWERED_QUESTIONS"
                ),
                "description": (
                    "Exact synthetic analysis result."
                    if covered
                    else "Required question remains explicitly unanswered."
                ),
                "required_for_task_completion": True,
                "source_question_node_ids": [node_id],
                "required_artifact_types": [],
                "required_validator_ids": [],
                "acceptance_criteria": [
                    {
                        "criterion_key": f"one_record_{position}",
                        "criterion_type": "MINIMUM_COUNT",
                        "target": record_type,
                        "operator": "GTE",
                        "expected_value": 1,
                    }
                ],
                "human_acceptance_required": False,
            }
        )
    return {
        "schema_version": "1.0.0",
        "proposed_by": model_executor_identity(**PROPOSER),
        "proposal_reason": "Bind all reviewed scope to one limited synthetic plan.",
        "scope_items": scope_items,
        "delivery_items": delivery_items,
    }


def delivery_scope_review(prepared: dict[str, Any]) -> dict[str, Any]:
    dimensions = prepared["context_packet"]["review_contract"]["required_dimensions"]
    return {
        "reviewer_id": model_executor_identity(**REVIEWER),
        "independent_review": True,
        "action": "APPROVE",
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": "PASS",
                "rationale": f"{dimension} passed in the system fixture.",
            }
            for dimension in dimensions
        ],
        "review_reason": "Independent deterministic review approved the exact scope.",
    }


def delivery_scope_decision() -> dict[str, Any]:
    return {
        "researcher_id": RESEARCHER_ID,
        "action": "APPROVE",
        "confirmed_scope_and_exclusions": True,
        "confirmed_delivery_and_acceptance_criteria": True,
        "confirmed_timing_and_change_disclosure": True,
        "confirmed_e2n_only_not_task_completion": True,
        "decision_reason": "Approve E2n only; this is not task completion.",
    }


def analysis_review(snapshot: dict[str, Any]) -> dict[str, Any]:
    context = snapshot["next_action_context"]
    return {
        "schema_version": "1.0.0",
        "task_id": snapshot["task_id"],
        "analysis_id": context["analysis_id"],
        "stage_manifest_sha256": context["stage_artifact"]["sha256"],
        "model_provenance": {
            "provider": "Deterministic-Test-Adapter",
            "model": "analysis-review-v1",
            "host": "M5_SYSTEM_TEST",
            "prompt_version": "analysis-review-v1",
            "role": "SCIENTIFIC_REVIEWER",
        },
        "recommendation": "APPROVE",
        "dimensions": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} passed for synthetic mechanics only.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "critical_issues": [],
        "warnings": ["Synthetic local fixture; no biomedical conclusion."],
        "approved_interpretation": "The synthetic local workflow completed.",
        "claim_boundary": "No scientific, causal, clinical or validation claim.",
        "limitations": ["Synthetic one-row local input."],
        "summary": "Approved only for deterministic orchestration testing.",
    }


def report_proposal(prepared: dict[str, Any]) -> dict[str, Any]:
    packet = prepared["context_packet"]["writing_packet"]
    source_scope = next(
        item for item in packet["scope_source_catalog"] if item["allowed_source_artifact_ids"]
    )
    scope_id = source_scope["scope_item_id"]
    artifact_id = source_scope["allowed_source_artifact_ids"][0]
    section_order = list(packet["writing_policy"]["required_body_sections"])
    units = []
    for position, section in enumerate(section_order, start=1):
        next_step = section == "NEXT_RESEARCH_STEPS"
        units.append(
            {
                "narrative_unit_id": f"narrative_unit_{position:016x}",
                "section": section,
                "position": 1,
                "text": (
                    "Further research is required before this question can be resolved."
                    if next_step
                    else "Current admitted synthetic sources do not support a complete claim."
                ),
                "unit_role": "NEXT_STEP" if next_step else "LIMITATION",
                "source_scope_item_ids": [scope_id],
                "source_scope_record_link_ids": [],
                "source_claim_record_ids": [],
                "source_content_unit_ids": [],
                "source_artifact_ids": [artifact_id],
                "allowed_claim_strength": ("FUTURE_RESEARCH_ONLY" if next_step else "NON_CLAIM"),
                "scope": {"scope_item_ids": [scope_id], "claim_record_scopes": []},
                "numeric_token_trace": [],
                "citation_trace": [],
                "review_status": "PENDING_INDEPENDENT_REVIEW",
            }
        )
    report = {
        "schema_version": "1.0.0",
        "report_id": "research_task_report_0000000000000000",
        "report_version": 1,
        "task_id": packet["task_id"],
        "report_kind": "SOURCE_BOUND_FULL_RESEARCH_TASK_REPORT",
        "body_status": packet["writing_mode"],
        "title": "Source-bound ResearchTask report",
        "generated_at_utc": packet["captured_at_utc"],
        "generated_by": "CONTROLLED_E2P_RESEARCH_TASK_REPORT_WRITER_V0.1",
        "source_report_writing_packet_id": packet["report_writing_packet_id"],
        "source_coverage_matrix_id": packet["coverage_matrix_id"],
        "source_coverage_epoch_id": packet["coverage_epoch_id"],
        "source_delivery_scope_contract_id": packet["delivery_scope_contract_id"],
        "section_order": section_order,
        "sections": [
            {
                "section_id": section,
                "position": position,
                "heading": section.replace("_", " ").title(),
                "narrative_unit_ids": [units[position - 1]["narrative_unit_id"]],
            }
            for position, section in enumerate(section_order, start=1)
        ],
        "narrative_units": units,
        "abstract": None,
        "discussion": None,
        "conclusion": None,
        "coverage_gaps": list(packet["coverage_gaps"]),
        "required_coverage_gaps": list(packet["required_coverage_gaps"]),
        "writing_mode_reason_codes": list(packet["writing_mode_reason_codes"]),
        "e2m_source_status": packet["e2m_source_status"],
        "permissions": {
            "complete_body_generated": packet["writing_mode"] == "COMPLETE_BODY",
            "can_proceed_to_task_completion_decision": False,
            "can_mark_research_task_complete": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    report["report_id"] = research_task_report_id(report)
    return report


def report_review(prepared: dict[str, Any]) -> dict[str, Any]:
    dimensions = prepared["context_packet"]["review_contract"]["required_dimensions"]
    return {
        "reviewer_id": model_executor_identity(**REVIEWER),
        "independent_review": True,
        "action": "APPROVE",
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": "PASS",
                "rationale": f"{dimension} passed for the exact limited report.",
            }
            for dimension in dimensions
        ],
        "review_reason": "The partial report preserves its exact gaps and limitations.",
    }


def report_decision() -> dict[str, Any]:
    return {
        "researcher_id": RESEARCHER_ID,
        "action": "APPROVE",
        "confirmed_exact_report_and_packet": True,
        "confirmed_scope_and_source_fidelity": True,
        "confirmed_claim_strength_and_inference_boundary": True,
        "confirmed_numeric_citation_and_limitations": True,
        "confirmed_no_causal_clinical_or_hypothesis_upgrade": True,
        "confirmed_task_completion_remains_separate": True,
        "decision_reason": "Approve the exact partial report without completing the task.",
    }


def terminal_decision() -> dict[str, Any]:
    return {
        "researcher_id": RESEARCHER_ID,
        "action": "ACCEPT_PARTIAL_AND_CLOSE",
        "confirmed_exact_sources_and_contract": True,
        "confirmed_effect_for_this_contract_version": True,
        "confirmed_report_status_gaps_and_limits": True,
        "confirmed_retry_exhausted": False,
        "confirmed_no_viable_alternative": False,
        "confirmed_no_acceptable_partial_deliverable": False,
        "decision_reason": "Accept the exact partial synthetic result and close this task.",
    }


def stage_receipt(
    prepared: dict[str, Any],
    *,
    result: dict[str, Any],
    executor: dict[str, str],
    session_digit: str,
    independence: str,
) -> list[dict[str, Any]]:
    request = prepared["model_action_request"]
    result_sha = hashlib.sha256(
        canonical_json_bytes(
            result,
            error_type=AssertionError,
            error_message="Cannot hash deterministic model result",
        )
    ).hexdigest()
    return [
        {
            "stage_name": request["expected_stage_names"][0],
            "host_tool_name": "m5_deterministic_system_adapter",
            "host_bridge_contract_version": "m5-0.1.0",
            "source_payload_sha256": request["context_payload_sha256"],
            "predecessor_result_sha256": None,
            "structured_result_sha256": result_sha,
            **executor,
            "host_session_label_sha256": session_digit * 64,
            "identity_assurance": "SELF_ASSERTED_HOST",
            "independence_assurance": independence,
            "runtime_verifiable_model_identity": False,
            "usage_disposition": "UNAVAILABLE",
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
        }
    ]
