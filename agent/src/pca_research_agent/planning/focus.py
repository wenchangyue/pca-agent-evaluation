"""Compile an honest executable focus from a broader reviewed question graph."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.capabilities.models import (
    CapabilityMaturity,
    CapabilityRetrievalResult,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.execution_constraints import (
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
    blocking_execution_constraints,
    capability_execution_scope,
)
from pca_research_agent.decomposition.models import (
    ContextValue,
    CriticalAmbiguity,
    DecompositionSource,
    GraphStatus,
    InformationStatus,
    PlaybookReference,
    ProstateCancerContext,
    QuestionGraphEdge,
    ResearchIntent,
    ResearchQuestionGraph,
    ResearchQuestionNode,
    ResearchSubject,
    ValidationResult,
    ValidationSeverity,
)
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundle,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.planning.builder import (
    CapabilitySelection,
    ResearchPlanBuilder,
    ResearchPlanError,
)
from pca_research_agent.planning.focus_prompts import (
    focused_plan_review_provider_input_payload,
    focused_plan_review_request_payload,
    focused_plan_selection_provider_input_payload,
)
from pca_research_agent.planning.models import PlanStatus, ResearchPlanGraph
from pca_research_agent.providers.openai_responses import (
    ProviderCallStore,
    ProviderCallStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.review.models import (
    MissingQuestion,
    MissingQuestionPriority,
    NodeReview,
    NodeReviewVerdict,
    ReviewDimensionResult,
    ReviewVerdict,
    ScientificReview,
    ScientificReviewSource,
    ScientificReviewStatus,
)
from pca_research_agent.review.service import (
    ScientificReviewer,
    ScientificReviewError,
)
from pca_research_agent.schema_validation import check_schema


class FocusedPlanError(ValueError):
    """Raised when a focused execution would hide or misstate source scope."""


def focused_plan_runtime_eligible_selections(
    retrieval: CapabilityRetrievalResult,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
    *,
    research_intent: ResearchIntent,
    capability_registry: CapabilityRegistry | None = None,
) -> tuple[dict[str, str], ...]:
    """Return exact retrieved candidates backed by the analysis Runtime."""

    if workflow_registry is not None and capability_registry is None:
        raise FocusedPlanError(
            "A custom AnalysisWorkflowRegistry requires its CapabilityRegistry"
        )
    capabilities = capability_registry or CapabilityRegistry()
    registry = workflow_registry or AnalysisWorkflowRegistry(capabilities)
    descriptors = {
        (item.capability_id, item.version): item
        for item in capabilities.capabilities()
    }
    eligible: list[dict[str, str]] = []
    for match in retrieval.node_matches:
        for candidate in match.candidates:
            try:
                registry.by_capability(candidate.capability_id, candidate.version)
            except AnalysisWorkflowRegistryError:
                continue
            descriptor = descriptors.get((candidate.capability_id, candidate.version))
            if descriptor is None:
                raise FocusedPlanError(
                    "Retrieved Runtime candidate is absent from CapabilityRegistry: "
                    f"{candidate.capability_id}@{candidate.version}"
                )
            execution_scope = capability_execution_scope(
                capability_class=descriptor.capability_class,
                network_required=descriptor.network_required,
                resource_ids=descriptor.resource_ids,
            )
            if blocking_execution_constraints(
                research_intent.constraints,
                is_data_analysis=execution_scope.is_data_analysis,
                requires_download=execution_scope.requires_data_download,
                uses_registered_dataset=execution_scope.uses_registered_dataset,
            ):
                continue
            eligible.append(
                {
                    "node_id": match.node_id,
                    "capability_id": candidate.capability_id,
                    "version": candidate.version,
                }
            )
    return tuple(
        sorted(
            eligible,
            key=lambda item: (
                item["node_id"],
                item["capability_id"],
                item["version"],
            ),
        )
    )


def focused_plan_runtime_blocking_execution_constraints(
    retrieval: CapabilityRetrievalResult,
    research_intent: ResearchIntent,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
    *,
    capability_registry: CapabilityRegistry | None = None,
    question_node_ids: AbstractSet[str] | None = None,
) -> tuple[str, ...]:
    """Explain which exact Intent restrictions removed Runtime candidates."""

    if workflow_registry is not None and capability_registry is None:
        raise FocusedPlanError(
            "A custom AnalysisWorkflowRegistry requires its CapabilityRegistry"
        )
    capabilities = capability_registry or CapabilityRegistry()
    registry = workflow_registry or AnalysisWorkflowRegistry(capabilities)
    descriptors = {
        (item.capability_id, item.version): item
        for item in capabilities.capabilities()
    }
    blocked: list[str] = []
    for match in retrieval.node_matches:
        if question_node_ids is not None and match.node_id not in question_node_ids:
            continue
        for candidate in match.candidates:
            try:
                registry.by_capability(candidate.capability_id, candidate.version)
            except AnalysisWorkflowRegistryError:
                continue
            descriptor = descriptors.get((candidate.capability_id, candidate.version))
            if descriptor is None:
                raise FocusedPlanError(
                    "Retrieved Runtime candidate is absent from CapabilityRegistry: "
                    f"{candidate.capability_id}@{candidate.version}"
                )
            execution_scope = capability_execution_scope(
                capability_class=descriptor.capability_class,
                network_required=descriptor.network_required,
                resource_ids=descriptor.resource_ids,
            )
            blocked.extend(
                blocking_execution_constraints(
                    research_intent.constraints,
                    is_data_analysis=execution_scope.is_data_analysis,
                    requires_download=execution_scope.requires_data_download,
                    uses_registered_dataset=execution_scope.uses_registered_dataset,
                )
            )
    return tuple(dict.fromkeys(blocked))


class FocusNodeDisposition(StrEnum):
    INCLUDED = "INCLUDED"
    EXCLUDED = "EXCLUDED"


class FocusCoverageState(StrEnum):
    COVERED_BY_FOCUS = "COVERED_BY_FOCUS"
    UNCOVERED = "UNCOVERED"


class FocusClassGapReason(StrEnum):
    NO_REGISTERED_IMPLEMENTATION = "NO_REGISTERED_IMPLEMENTATION"
    REGISTERED_BUT_INAPPLICABLE = "REGISTERED_BUT_INAPPLICABLE"
    APPLICABLE_NOT_SELECTED = "APPLICABLE_NOT_SELECTED"


class FocusDependencyDisposition(StrEnum):
    RETAINED = "RETAINED"
    OMITTED = "OMITTED"


class FocusedExecutionDecisionAction(StrEnum):
    APPROVE_FOCUSED_EXECUTION = "APPROVE_FOCUSED_EXECUTION"


@dataclass(frozen=True, slots=True)
class FocusCapabilitySelection:
    node_id: str
    capability_id: str
    version: str
    focus_reason: str


@dataclass(frozen=True, slots=True)
class ResolvedFocusSelection:
    node_id: str
    capability_class: str
    capability_id: str
    version: str
    maturity: str
    focus_reason: str


@dataclass(frozen=True, slots=True)
class FocusClassGap:
    node_id: str
    capability_class: str
    reason_code: FocusClassGapReason
    candidate_capability_versions: tuple[str, ...]
    rejected_capability_versions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FocusNodePartition:
    node_id: str
    disposition: FocusNodeDisposition
    selected_capability_classes: tuple[str, ...]
    omitted_capability_classes: tuple[str, ...]
    retained_dependency_node_ids: tuple[str, ...]
    omitted_dependency_node_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class FocusDependencyPartition:
    source_node_id: str
    dependency_node_id: str
    disposition: FocusDependencyDisposition
    reason: str


@dataclass(frozen=True, slots=True)
class FocusCoverageBudget:
    source_question_node_count: int
    included_question_node_count: int
    source_capability_class_count: int
    selected_capability_class_count: int
    source_dependency_count: int
    retained_dependency_count: int


@dataclass(frozen=True, slots=True)
class FocusedPlanCandidate:
    schema_version: str
    focused_plan_candidate_id: str
    task_id: str
    proposed_by: str
    proposal_reason: str
    source_decomposition_bundle_id: str
    source_decomposition_bundle_artifact: dict[str, Any]
    source_intent_id: str
    source_graph_id: str
    source_review_id: str
    source_retrieval_id: str
    registry_version: str
    selection_policy_registry_sha256: str
    playbook_registry_sha256: str
    focused_graph: ResearchQuestionGraph
    selections: tuple[ResolvedFocusSelection, ...]
    node_partitions: tuple[FocusNodePartition, ...]
    class_gaps: tuple[FocusClassGap, ...]
    dependency_partitions: tuple[FocusDependencyPartition, ...]
    coverage_budget: FocusCoverageBudget
    full_scope_claim: bool
    omitted_scope_must_remain_visible: bool
    status: str
    next_stage: str
    can_build_plan: bool
    proposal_provider_call_id: str | None = None
    host_model_action_source_binding: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.proposal_provider_call_id is None:
            payload.pop("proposal_provider_call_id")
        if self.host_model_action_source_binding is None:
            payload.pop("host_model_action_source_binding")
        payload["focused_graph"] = self.focused_graph.to_dict()
        return _json_value(payload)

    def review_context(self) -> dict[str, Any]:
        """Return the omissions that the second reviewer must see."""
        payload = {
            "focused_plan_candidate_id": self.focused_plan_candidate_id,
            "source_decomposition_bundle_id": self.source_decomposition_bundle_id,
            "source_graph_id": self.source_graph_id,
            "source_review_id": self.source_review_id,
            "source_retrieval_id": self.source_retrieval_id,
            "registry_version": self.registry_version,
            "selection_policy_registry_sha256": (
                self.selection_policy_registry_sha256
            ),
            "playbook_registry_sha256": self.playbook_registry_sha256,
            "selections": [_json_value(asdict(item)) for item in self.selections],
            "node_partitions": [
                _json_value(asdict(item)) for item in self.node_partitions
            ],
            "class_gaps": [_json_value(asdict(item)) for item in self.class_gaps],
            "dependency_partitions": [
                _json_value(asdict(item)) for item in self.dependency_partitions
            ],
            "coverage_budget": _json_value(asdict(self.coverage_budget)),
            "full_scope_claim": self.full_scope_claim,
            "review_instruction": (
                "Review whether this limited executable focus is scientifically honest. "
                "Every omitted source node, capability class, and dependency remains an "
                "uncompleted scope item; approval must not imply full-task coverage."
            ),
        }
        if self.host_model_action_source_binding is not None:
            payload["host_model_action_source_binding"] = dict(
                self.host_model_action_source_binding
            )
        return payload


@dataclass(frozen=True, slots=True)
class FocusedPlanReviewReceipt:
    schema_version: str
    focused_plan_review_receipt_id: str
    focused_plan_candidate_id: str
    focused_graph_id: str
    review_packet_sha256: str
    scientific_review: ScientificReview
    review_provider_call_id: str | None = None
    host_model_action_source_binding: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.review_provider_call_id is None:
            payload.pop("review_provider_call_id")
        if self.host_model_action_source_binding is None:
            payload.pop("host_model_action_source_binding")
        payload["scientific_review"] = self.scientific_review.to_dict()
        return _json_value(payload)


@dataclass(frozen=True, slots=True)
class FocusedPlanResearcherDecision:
    schema_version: str
    focused_plan_researcher_decision_id: str
    focused_plan_candidate_id: str
    focused_plan_review_receipt_id: str
    action: FocusedExecutionDecisionAction
    researcher_id: str
    decision_reason: str
    reviewed_all_node_exclusions: bool
    reviewed_all_capability_class_gaps: bool
    reviewed_all_dependency_omissions: bool
    confirms_full_scope_claim_false: bool
    confirms_omitted_scope_remains_uncompleted: bool
    approved_experimental_capabilities: tuple[str, ...]
    decided_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))


@dataclass(frozen=True, slots=True)
class FocusedDeliveryScopeSeedItem:
    source_question_node_id: str
    priority: str
    delivery_scope_disposition: FocusNodeDisposition
    execution_focus_disposition: FocusNodeDisposition
    coverage_state: FocusCoverageState
    delivery_scope_reason: str
    execution_focus_reason: str
    included_capability_classes: tuple[str, ...]
    excluded_capability_classes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FocusedPlanCompilationManifest:
    schema_version: str
    focused_plan_compilation_id: str
    task_id: str
    focused_plan_candidate_id: str
    focused_plan_review_receipt_id: str
    focused_plan_researcher_decision_id: str
    source_decomposition_bundle_id: str
    source_graph_id: str
    focused_graph_id: str
    focused_review_id: str
    plan_id: str
    registry_version: str
    selection_policy_registry_sha256: str
    playbook_registry_sha256: str
    e2n_scope_seed: tuple[FocusedDeliveryScopeSeedItem, ...]
    full_scope_claim: bool
    omitted_scope_must_remain_visible: bool
    status: str
    next_stage: str
    can_execute: bool

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))


@dataclass(frozen=True, slots=True)
class FocusedPlanCompilationResult:
    candidate: FocusedPlanCandidate
    review_receipt: FocusedPlanReviewReceipt
    researcher_decision: FocusedPlanResearcherDecision
    plan: ResearchPlanGraph
    manifest: FocusedPlanCompilationManifest


class FocusedPlanReviewClient(Protocol):
    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Review a focused graph with its complete source-scope omissions."""


class _StaticReviewClient:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = payload

    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        del payload
        return self._payload


class FocusedPlanReviewer:
    """Bind a second scientific review to the full focus-provenance packet."""

    def __init__(self, client: FocusedPlanReviewClient | None = None) -> None:
        self._client = client

    @staticmethod
    def build_model_request(candidate: FocusedPlanCandidate) -> dict[str, Any]:
        """Return the exact graph-plus-omission packet for independent review."""

        return _focused_review_request(candidate)

    def review(
        self,
        candidate: FocusedPlanCandidate,
        *,
        review_provider_call_id: str | None = None,
    ) -> FocusedPlanReviewReceipt:
        request = _focused_review_request(candidate)
        packet_sha256 = _sha256(request)
        if self._client is None:
            raise FocusedPlanError("Focused scientific review client is required")
        if (
            candidate.host_model_action_source_binding is not None
            and review_provider_call_id is not None
        ):
            raise FocusedPlanError(
                "Host focused review cannot bind a Provider call receipt"
            )
        output = self._client.review_question_graph(request)
        try:
            scientific_review = ScientificReviewer(
                _StaticReviewClient(output)
            ).review(candidate.focused_graph)
        except ScientificReviewError as error:
            raise FocusedPlanError(str(error)) from error
        receipt = FocusedPlanReviewReceipt(
            schema_version=(
                "1.2.0"
                if candidate.host_model_action_source_binding is not None
                else "1.1.0"
                if review_provider_call_id is not None
                else "1.0.0"
            ),
            focused_plan_review_receipt_id="",
            focused_plan_candidate_id=candidate.focused_plan_candidate_id,
            focused_graph_id=candidate.focused_graph.graph_id,
            review_packet_sha256=packet_sha256,
            scientific_review=scientific_review,
            review_provider_call_id=review_provider_call_id,
            host_model_action_source_binding=(
                dict(candidate.host_model_action_source_binding)
                if candidate.host_model_action_source_binding is not None
                else None
            ),
        )
        receipt = replace(
            receipt,
            focused_plan_review_receipt_id=_content_id(
                "focused_review", receipt.to_dict(),
                blank_field="focused_plan_review_receipt_id",
            ),
        )
        return receipt


class FocusedPlanCompiler:
    """Derive, review, and authorize a partial executable graph."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )
        self._bundles = TaskDecompositionBundleStore(self._runs_root)
        self._schema_root = resource_root() / "schemas"
        self._now = now or (lambda: datetime.now(UTC))

    def _validate_host_source_binding(
        self,
        *,
        task_id: str,
        source_binding: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        if source_binding is None:
            return None
        payload = dict(source_binding)
        self._validate_schema(
            payload,
            "host_model_action_source_binding.schema.json",
        )
        if payload.get("task_id") != task_id or payload.get(
            "action_type"
        ) != "FOCUS_SELECT":
            raise FocusedPlanError(
                "Host source binding does not match the focused-plan task"
            )
        expected_attempt = (
            "m4e-focus-select-"
            f"{str(payload['expected_action_key_sha256'])[:16]}"
        )
        if payload.get("child_attempt_label") != expected_attempt:
            raise FocusedPlanError(
                "Host source binding attempt does not match its action key"
            )
        return payload

    def propose(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
        source_graph: ResearchQuestionGraph,
        source_review: ScientificReview,
        selections: tuple[FocusCapabilitySelection, ...],
        proposed_by: str,
        proposal_reason: str,
        proposal_provider_call_id: str | None = None,
        host_model_action_source_binding: Mapping[str, Any] | None = None,
    ) -> FocusedPlanCandidate:
        if not task_id.strip() or not proposed_by.strip() or not proposal_reason.strip():
            raise FocusedPlanError(
                "task_id, proposed_by, and proposal_reason must not be empty"
            )
        if not selections:
            raise FocusedPlanError("Focused plan requires at least one exact selection")
        host_source_binding = self._validate_host_source_binding(
            task_id=task_id,
            source_binding=host_model_action_source_binding,
        )
        if host_source_binding is not None and proposal_provider_call_id is not None:
            raise FocusedPlanError(
                "Host focused proposal cannot bind a Provider call receipt"
            )
        try:
            bundle = self._bundles.load(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
            )
        except TaskDecompositionBundleStoreError as error:
            raise FocusedPlanError(str(error)) from error
        self._verify_source_bundle(
            bundle=bundle,
            graph=source_graph,
            review=source_review,
        )

        retrieval = CapabilityRetriever(self._capability_registry).retrieve(
            source_graph,
            source_review,
        )
        self._verify_proposal_provider_call(
            task_id=task_id,
            provider_call_id=proposal_provider_call_id,
            proposed_by=proposed_by.strip(),
            proposal_reason=proposal_reason.strip(),
            source_graph=source_graph,
            source_review=source_review,
            source_retrieval=retrieval.to_dict(),
            selections=selections,
        )
        match_by_node = {item.node_id: item for item in retrieval.node_matches}
        graph_nodes = {item.node_id: item for item in source_graph.nodes}
        descriptors = {
            (item.capability_id, item.version): item
            for item in self._capability_registry.capabilities()
        }
        runtime_eligible_keys = {
            (item["node_id"], item["capability_id"], item["version"])
            for item in focused_plan_runtime_eligible_selections(
                retrieval,
                self._workflow_registry,
                research_intent=source_graph.intent,
                capability_registry=self._capability_registry,
            )
        }
        resolved: list[ResolvedFocusSelection] = []
        seen_keys: set[tuple[str, str, str]] = set()
        seen_node_classes: set[tuple[str, str]] = set()
        for selection in selections:
            if not selection.focus_reason.strip():
                raise FocusedPlanError("Every focus selection requires a reason")
            key = (selection.node_id, selection.capability_id, selection.version)
            if key in seen_keys:
                raise FocusedPlanError("Duplicate focus selection: each (node_id, capability_id, version) must be unique")
            seen_keys.add(key)
            node = graph_nodes.get(selection.node_id)
            match = match_by_node.get(selection.node_id)
            descriptor = descriptors.get((selection.capability_id, selection.version))
            if node is None or match is None or descriptor is None:
                raise FocusedPlanError("Focus selection references an unknown source object; copy node_id, capability_id "
                                       "and version together from capability_retrieval.node_matches candidates")
            if not any(
                candidate.capability_id == selection.capability_id
                and candidate.version == selection.version
                for candidate in match.candidates
            ):
                raise FocusedPlanError(
                    "Focus selection is not an exact applicable retrieval candidate; copy node_id, "
                    "capability_id and version together from capability_retrieval.node_matches candidates"
                )
            if key not in runtime_eligible_keys:
                execution_scope = capability_execution_scope(
                    capability_class=descriptor.capability_class,
                    network_required=descriptor.network_required,
                    resource_ids=descriptor.resource_ids,
                )
                descriptor_constraints = blocking_execution_constraints(
                    source_graph.intent.constraints,
                    is_data_analysis=execution_scope.is_data_analysis,
                    requires_download=execution_scope.requires_data_download,
                    uses_registered_dataset=execution_scope.uses_registered_dataset,
                )
                if descriptor_constraints and self._workflow_registry.requires_native_admission(
                    selection.capability_id, selection.version
                ):
                    descriptor_constraints = tuple(
                        code for code in descriptor_constraints
                        if code not in {
                            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
                        }
                    )
                if descriptor_constraints:
                    raise FocusedPlanError(
                        "Focused selection is blocked by ResearchIntent execution "
                        f"constraints: {list(descriptor_constraints)}"
                    )
            class_key = (selection.node_id, descriptor.capability_class)
            if class_key in seen_node_classes:
                raise FocusedPlanError(
                    "Focused v0.1 permits one exact implementation per node/class"
                )
            seen_node_classes.add(class_key)
            try:
                registration = self._workflow_registry.by_capability(
                    selection.capability_id,
                    selection.version,
                )
            except AnalysisWorkflowRegistryError as error:
                raise FocusedPlanError(
                    "Focused v0.1 only permits exact capabilities registered in "
                    "AnalysisWorkflowRegistry"
                ) from error
            if registration.adapter != descriptor.adapter:
                raise FocusedPlanError("Plan Runtime adapter does not match Capability")
            resolved.append(
                ResolvedFocusSelection(
                    node_id=selection.node_id,
                    capability_class=descriptor.capability_class,
                    capability_id=selection.capability_id,
                    version=selection.version,
                    maturity=descriptor.maturity.value,
                    focus_reason=selection.focus_reason.strip(),
                )
            )

        resolved_tuple = tuple(
            sorted(
                resolved,
                key=lambda item: (
                    item.node_id,
                    item.capability_class,
                    item.capability_id,
                    item.version,
                ),
            )
        )
        selected_nodes = {item.node_id for item in resolved_tuple}
        selected_classes: dict[str, set[str]] = defaultdict(set)
        for item in resolved_tuple:
            selected_classes[item.node_id].add(item.capability_class)

        class_gaps = self._class_gaps(
            source_graph=source_graph,
            match_by_node=match_by_node,
            selected_classes=selected_classes,
        )
        dependency_partitions = self._dependency_partitions(
            source_graph=source_graph,
            selected_nodes=selected_nodes,
        )
        node_partitions = self._node_partitions(
            source_graph=source_graph,
            selected_nodes=selected_nodes,
            selected_classes=selected_classes,
        )
        focus_key = {
            "task_id": task_id,
            "source_decomposition_bundle_id": decomposition_bundle_id,
            "source_graph_id": source_graph.graph_id,
            "source_review_id": source_review.review_id,
            "source_retrieval_id": retrieval.retrieval_id,
            "registry_version": retrieval.registry_version,
            "selection_policy_registry_sha256": (
                retrieval.selection_policy_registry_sha256
            ),
            "playbook_registry_sha256": (
                self._capability_registry.playbook_registry_sha256
            ),
            "selections": [_json_value(asdict(item)) for item in resolved_tuple],
            "node_partitions": [_json_value(asdict(item)) for item in node_partitions],
            "class_gaps": [_json_value(asdict(item)) for item in class_gaps],
            "dependency_partitions": [
                _json_value(asdict(item)) for item in dependency_partitions
            ],
        }
        if host_source_binding is not None:
            focus_key["host_model_action_source_binding"] = host_source_binding
        focused_graph_id = f"rqg_{hashlib.sha256(_canonical(focus_key)).hexdigest()[:16]}"
        focused_graph = self._focused_graph(
            source_graph=source_graph,
            focused_graph_id=focused_graph_id,
            resolved=resolved_tuple,
            selected_nodes=selected_nodes,
        )
        coverage = FocusCoverageBudget(
            source_question_node_count=len(source_graph.nodes),
            included_question_node_count=len(selected_nodes),
            source_capability_class_count=sum(
                len(set(node.candidate_capability_classes))
                for node in source_graph.nodes
            ),
            selected_capability_class_count=len(
                {(item.node_id, item.capability_class) for item in resolved_tuple}
            ),
            source_dependency_count=sum(
                len(set(node.dependencies)) for node in source_graph.nodes
            ),
            retained_dependency_count=sum(
                item.disposition is FocusDependencyDisposition.RETAINED
                for item in dependency_partitions
            ),
        )
        candidate = FocusedPlanCandidate(
            schema_version=(
                "1.2.0"
                if host_source_binding is not None
                else "1.1.0"
                if proposal_provider_call_id is not None
                else "1.0.0"
            ),
            focused_plan_candidate_id="",
            task_id=task_id,
            proposed_by=proposed_by.strip(),
            proposal_reason=proposal_reason.strip(),
            source_decomposition_bundle_id=decomposition_bundle_id,
            source_decomposition_bundle_artifact=dict(
                bundle.artifact_index_artifact
            ),
            source_intent_id=source_graph.intent.intent_id,
            source_graph_id=source_graph.graph_id,
            source_review_id=source_review.review_id,
            source_retrieval_id=retrieval.retrieval_id,
            registry_version=retrieval.registry_version,
            selection_policy_registry_sha256=(
                retrieval.selection_policy_registry_sha256
            ),
            playbook_registry_sha256=(
                self._capability_registry.playbook_registry_sha256
            ),
            focused_graph=focused_graph,
            selections=resolved_tuple,
            node_partitions=node_partitions,
            class_gaps=class_gaps,
            dependency_partitions=dependency_partitions,
            coverage_budget=coverage,
            full_scope_claim=False,
            omitted_scope_must_remain_visible=True,
            status="SCIENTIFIC_REVIEW_REQUIRED",
            next_stage="FOCUSED_SCIENTIFIC_REVIEW",
            can_build_plan=False,
            proposal_provider_call_id=proposal_provider_call_id,
            host_model_action_source_binding=host_source_binding,
        )
        candidate = replace(
            candidate,
            focused_plan_candidate_id=_content_id(
                "focused_candidate",
                candidate.to_dict(),
                blank_field="focused_plan_candidate_id",
            ),
        )
        self._validate_schema(
            focused_graph.to_dict(),
            "research_question_graph.schema.json",
        )
        self._validate_schema(
            candidate.to_dict(),
            "focused_plan_candidate.schema.json",
        )
        return candidate

    def rebuild_candidate(
        self,
        payload: Mapping[str, Any],
    ) -> FocusedPlanCandidate:
        """Recreate one candidate from immutable sources and exact proposal fields."""

        try:
            task_id = _strict_string(payload, "task_id")
            decomposition_bundle_id = _strict_string(
                payload,
                "source_decomposition_bundle_id",
            )
            if (
                _strict_string(payload, "registry_version")
                != self._capability_registry.registry_version
                or _strict_string(
                    payload,
                    "selection_policy_registry_sha256",
                )
                != self._capability_registry.selection_policy_registry_sha256
                or _strict_string(payload, "playbook_registry_sha256")
                != self._capability_registry.playbook_registry_sha256
            ):
                raise FocusedPlanError(
                    "Capability, selection-policy, or Playbook Registry changed "
                    "after focus proposal"
                )
            bundle = self._bundles.load(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
            )
            graph = research_question_graph_from_payload(bundle.question_graph)
            review = scientific_review_from_payload(bundle.scientific_review)
            raw_selections = payload["selections"]
            if not isinstance(raw_selections, list) or not raw_selections:
                raise FocusedPlanError(
                    "Focused candidate selections must be a non-empty array"
                )
            selections = tuple(
                FocusCapabilitySelection(
                    node_id=_strict_string(item, "node_id"),
                    capability_id=_strict_string(item, "capability_id"),
                    version=_strict_string(item, "version"),
                    focus_reason=_strict_string(item, "focus_reason"),
                )
                for item in raw_selections
                if isinstance(item, Mapping)
            )
            if len(selections) != len(raw_selections):
                raise FocusedPlanError(
                    "Every focused candidate selection must be an object"
                )
            candidate = self.propose(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                source_graph=graph,
                source_review=review,
                selections=selections,
                proposed_by=_strict_string(payload, "proposed_by"),
                proposal_reason=_strict_string(payload, "proposal_reason"),
                proposal_provider_call_id=(
                    _strict_string(payload, "proposal_provider_call_id")
                    if _strict_string(payload, "schema_version") == "1.1.0"
                    else None
                ),
                host_model_action_source_binding=(
                    _mapping_value(
                        payload,
                        "host_model_action_source_binding",
                    )
                    if _strict_string(payload, "schema_version") == "1.2.0"
                    else None
                ),
            )
        except FocusedPlanError:
            raise
        except (
            TaskDecompositionBundleStoreError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise FocusedPlanError(
                "Focused candidate payload cannot be replayed"
            ) from error
        if _canonical(candidate.to_dict()) != _canonical(payload):
            raise FocusedPlanError(
                "Focused candidate input differs from deterministic source replay"
            )
        return self.verify_candidate(candidate)

    def verify_review_receipt(
        self,
        *,
        candidate: FocusedPlanCandidate,
        review_receipt: FocusedPlanReviewReceipt,
    ) -> FocusedPlanReviewReceipt:
        """Verify one approved second-review receipt against its exact candidate."""

        self.verify_candidate(candidate)
        self._validate_schema(
            review_receipt.to_dict(),
            "focused_plan_review_receipt.schema.json",
        )
        self._validate_schema(
            review_receipt.scientific_review.to_dict(),
            "scientific_review.schema.json",
        )
        expected_receipt_id = _content_id(
            "focused_review",
            review_receipt.to_dict(),
            blank_field="focused_plan_review_receipt_id",
        )
        if expected_receipt_id != review_receipt.focused_plan_review_receipt_id:
            raise FocusedPlanError("Focused review receipt identity is invalid")
        if review_receipt.focused_plan_candidate_id != candidate.focused_plan_candidate_id:
            raise FocusedPlanError("Focused review belongs to another candidate")
        if review_receipt.focused_graph_id != candidate.focused_graph.graph_id:
            raise FocusedPlanError("Focused review graph identity is invalid")
        if review_receipt.host_model_action_source_binding != (
            candidate.host_model_action_source_binding
        ):
            raise FocusedPlanError(
                "Focused review Host source binding differs from its candidate"
            )
        accepted_packet_hashes = {_sha256(_focused_review_request(candidate))}
        if review_receipt.schema_version == "1.0.0":
            accepted_packet_hashes.add(
                _sha256(_legacy_focused_review_request(candidate))
            )
        if review_receipt.review_packet_sha256 not in accepted_packet_hashes:
            raise FocusedPlanError(
                "Focused review did not bind the current omission packet"
            )
        self._verify_review_provider_call(
            candidate=candidate,
            review_receipt=review_receipt,
        )
        review = review_receipt.scientific_review
        if review.review_id == candidate.source_review_id:
            raise FocusedPlanError("Focused graph requires a second scientific review")
        if (
            review.graph_id != candidate.focused_graph.graph_id
            or review.status is not ScientificReviewStatus.APPROVED
            or not review.can_proceed_to_capability_retrieval
        ):
            raise FocusedPlanError("Focused scientific review has not approved execution")
        return review_receipt

    def finalize(
        self,
        *,
        candidate: FocusedPlanCandidate,
        review_receipt: FocusedPlanReviewReceipt,
        researcher_id: str,
        decision_reason: str,
        reviewed_all_node_exclusions: bool,
        reviewed_all_capability_class_gaps: bool,
        reviewed_all_dependency_omissions: bool,
        confirms_full_scope_claim_false: bool,
        confirms_omitted_scope_remains_uncompleted: bool,
        approved_experimental_capabilities: tuple[str, ...],
    ) -> FocusedPlanCompilationResult:
        self.verify_review_receipt(
            candidate=candidate,
            review_receipt=review_receipt,
        )
        review = review_receipt.scientific_review
        if not researcher_id.strip() or not decision_reason.strip():
            raise FocusedPlanError("Researcher identity and decision reason are required")
        if researcher_id.strip().casefold() == candidate.proposed_by.strip().casefold():
            raise FocusedPlanError("Focused proposal author cannot approve the same focus")
        attestations = (
            reviewed_all_node_exclusions,
            reviewed_all_capability_class_gaps,
            reviewed_all_dependency_omissions,
            confirms_full_scope_claim_false,
            confirms_omitted_scope_remains_uncompleted,
        )
        if not all(attestations):
            raise FocusedPlanError("Every focused-execution attestation must be true")

        required_experimental_approvals = tuple(
            sorted(
                f"{item.capability_id}@{item.version}"
                for item in candidate.selections
                if item.maturity == CapabilityMaturity.EXPERIMENTAL.value
            )
        )
        experimental_approvals = tuple(sorted(approved_experimental_capabilities))
        if (
            len(set(experimental_approvals)) != len(experimental_approvals)
            or experimental_approvals != required_experimental_approvals
        ):
            raise FocusedPlanError(
                "Experimental Capability approvals must exactly match selected "
                "EXPERIMENTAL versions; approved_experimental_capabilities must equal "
                f"{list(required_experimental_approvals)} without duplicates"
            )
        decision = FocusedPlanResearcherDecision(
            schema_version="1.0.0",
            focused_plan_researcher_decision_id="",
            focused_plan_candidate_id=candidate.focused_plan_candidate_id,
            focused_plan_review_receipt_id=(
                review_receipt.focused_plan_review_receipt_id
            ),
            action=FocusedExecutionDecisionAction.APPROVE_FOCUSED_EXECUTION,
            researcher_id=researcher_id.strip(),
            decision_reason=decision_reason.strip(),
            reviewed_all_node_exclusions=reviewed_all_node_exclusions,
            reviewed_all_capability_class_gaps=(
                reviewed_all_capability_class_gaps
            ),
            reviewed_all_dependency_omissions=reviewed_all_dependency_omissions,
            confirms_full_scope_claim_false=confirms_full_scope_claim_false,
            confirms_omitted_scope_remains_uncompleted=(
                confirms_omitted_scope_remains_uncompleted
            ),
            approved_experimental_capabilities=experimental_approvals,
            decided_at_utc=_utc_timestamp(self._now()),
        )
        decision = replace(
            decision,
            focused_plan_researcher_decision_id=_content_id(
                "focused_decision",
                decision.to_dict(),
                blank_field="focused_plan_researcher_decision_id",
            ),
        )
        self._validate_schema(
            decision.to_dict(),
            "focused_plan_researcher_decision.schema.json",
        )

        selections = tuple(
            CapabilitySelection(
                node_id=item.node_id,
                capability_id=item.capability_id,
                version=item.version,
            )
            for item in candidate.selections
        )
        try:
            plan = ResearchPlanBuilder(self._capability_registry).build(
                task_id=candidate.task_id,
                graph=candidate.focused_graph,
                review=review,
                selections=selections,
                experimental_approvals=experimental_approvals,
            )
        except ResearchPlanError as error:
            raise FocusedPlanError(str(error)) from error
        if plan.status is not PlanStatus.READY or not plan.can_execute:
            raise FocusedPlanError("Approved focus did not produce a READY plan")
        for node in plan.nodes:
            try:
                self._workflow_registry.by_capability(
                    node.capability_id,
                    node.capability_version,
                )
            except AnalysisWorkflowRegistryError as error:
                raise FocusedPlanError(
                    "READY plan contains a capability absent from Plan Runtime"
                ) from error

        scope_seed = tuple(
            FocusedDeliveryScopeSeedItem(
                source_question_node_id=item.node_id,
                priority="REQUIRED",
                delivery_scope_disposition=FocusNodeDisposition.INCLUDED,
                execution_focus_disposition=item.disposition,
                coverage_state=(
                    FocusCoverageState.COVERED_BY_FOCUS
                    if item.disposition is FocusNodeDisposition.INCLUDED
                    else FocusCoverageState.UNCOVERED
                ),
                delivery_scope_reason=(
                    "D-065 keeps every reviewed source question REQUIRED and "
                    "INCLUDED until a separate researcher-approved scope change."
                ),
                execution_focus_reason=item.reason,
                included_capability_classes=item.selected_capability_classes,
                excluded_capability_classes=item.omitted_capability_classes,
            )
            for item in candidate.node_partitions
        )
        manifest = FocusedPlanCompilationManifest(
            schema_version="1.0.0",
            focused_plan_compilation_id="",
            task_id=candidate.task_id,
            focused_plan_candidate_id=candidate.focused_plan_candidate_id,
            focused_plan_review_receipt_id=(
                review_receipt.focused_plan_review_receipt_id
            ),
            focused_plan_researcher_decision_id=(
                decision.focused_plan_researcher_decision_id
            ),
            source_decomposition_bundle_id=(
                candidate.source_decomposition_bundle_id
            ),
            source_graph_id=candidate.source_graph_id,
            focused_graph_id=candidate.focused_graph.graph_id,
            focused_review_id=review.review_id,
            plan_id=plan.plan_id,
            registry_version=candidate.registry_version,
            selection_policy_registry_sha256=(
                candidate.selection_policy_registry_sha256
            ),
            playbook_registry_sha256=candidate.playbook_registry_sha256,
            e2n_scope_seed=scope_seed,
            full_scope_claim=False,
            omitted_scope_must_remain_visible=True,
            status="READY",
            next_stage="PLAN_PERSISTENCE_AND_E2N_SCOPE_PROPOSAL",
            can_execute=True,
        )
        manifest = replace(
            manifest,
            focused_plan_compilation_id=_content_id(
                "focused_compilation",
                manifest.to_dict(),
                blank_field="focused_plan_compilation_id",
            ),
        )
        self._validate_schema(
            plan.to_dict(),
            "research_plan_graph.schema.json",
        )
        self._validate_schema(
            manifest.to_dict(),
            "focused_plan_compilation_manifest.schema.json",
        )
        return FocusedPlanCompilationResult(
            candidate=candidate,
            review_receipt=review_receipt,
            researcher_decision=decision,
            plan=plan,
            manifest=manifest,
        )

    def verify_candidate(
        self,
        candidate: FocusedPlanCandidate,
    ) -> FocusedPlanCandidate:
        """Revalidate one candidate against its immutable source and live registries."""

        self._verify_candidate_for_finalization(candidate)
        return candidate

    def verify_result(
        self,
        result: FocusedPlanCompilationResult,
    ) -> FocusedPlanCompilationResult:
        """Replay finalization at the recorded decision time and compare every output."""

        decision = result.researcher_decision
        self._validate_schema(
            decision.to_dict(),
            "focused_plan_researcher_decision.schema.json",
        )
        try:
            decided_at = datetime.fromisoformat(decision.decided_at_utc)
        except ValueError as error:
            raise FocusedPlanError(
                "Focused researcher decision time is invalid"
            ) from error
        if _utc_timestamp(decided_at) != decision.decided_at_utc:
            raise FocusedPlanError(
                "Focused researcher decision time must be canonical UTC"
            )

        replay = FocusedPlanCompiler(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            now=lambda: decided_at,
        ).finalize(
            candidate=result.candidate,
            review_receipt=result.review_receipt,
            researcher_id=decision.researcher_id,
            decision_reason=decision.decision_reason,
            reviewed_all_node_exclusions=decision.reviewed_all_node_exclusions,
            reviewed_all_capability_class_gaps=(
                decision.reviewed_all_capability_class_gaps
            ),
            reviewed_all_dependency_omissions=(
                decision.reviewed_all_dependency_omissions
            ),
            confirms_full_scope_claim_false=(
                decision.confirms_full_scope_claim_false
            ),
            confirms_omitted_scope_remains_uncompleted=(
                decision.confirms_omitted_scope_remains_uncompleted
            ),
            approved_experimental_capabilities=(
                decision.approved_experimental_capabilities
            ),
        )
        comparisons = (
            ("candidate", result.candidate.to_dict(), replay.candidate.to_dict()),
            (
                "review receipt",
                result.review_receipt.to_dict(),
                replay.review_receipt.to_dict(),
            ),
            (
                "researcher decision",
                result.researcher_decision.to_dict(),
                replay.researcher_decision.to_dict(),
            ),
            ("ResearchPlanGraph", result.plan.to_dict(), replay.plan.to_dict()),
            (
                "compilation manifest",
                result.manifest.to_dict(),
                replay.manifest.to_dict(),
            ),
        )
        for label, actual, expected in comparisons:
            if _canonical(actual) != _canonical(expected):
                raise FocusedPlanError(
                    f"Focused compilation {label} differs from deterministic replay"
                )
        return result

    def _verify_proposal_provider_call(
        self,
        *,
        task_id: str,
        provider_call_id: str | None,
        proposed_by: str,
        proposal_reason: str,
        source_graph: ResearchQuestionGraph,
        source_review: ScientificReview,
        source_retrieval: Mapping[str, Any],
        selections: tuple[FocusCapabilitySelection, ...],
    ) -> None:
        if provider_call_id is None:
            return
        try:
            provider_bundle = ProviderCallStore(self._runs_root).load(
                task_id=task_id,
                call_id=provider_call_id,
            )
        except ProviderCallStoreError as error:
            raise FocusedPlanError(
                "Focused proposal Provider call cannot be verified"
            ) from error
        receipt = provider_bundle.receipt
        parsed_output = provider_bundle.outcome.get("parsed_output")
        expected_input = _json_value(
            focused_plan_selection_provider_input_payload(
                source_graph.to_dict(),
                source_review.to_dict(),
                source_retrieval,
                focused_plan_runtime_eligible_selections(
                    CapabilityRetriever(self._capability_registry).retrieve(
                        source_graph,
                        source_review,
                    ),
                    self._workflow_registry,
                    research_intent=source_graph.intent,
                    capability_registry=self._capability_registry,
                ),
            )
        )
        if (
            receipt.status != "SUCCESS"
            or receipt.provider != "OpenAI"
            or receipt.operation != "focused_plan_selection"
            or receipt.call_id != provider_call_id
            or proposed_by != f"{receipt.provider}:{receipt.model_requested}"
            or provider_bundle.request.get("input_payload") != expected_input
            or not isinstance(parsed_output, Mapping)
        ):
            raise FocusedPlanError(
                "Focused proposal is not bound to its exact successful Provider call"
            )
        self._validate_schema(
            parsed_output,
            "focused_plan_selection_candidate.schema.json",
        )
        expected_output = {
            "proposal_reason": proposal_reason,
            "selections": sorted(
                (_json_value(asdict(item)) for item in selections),
                key=lambda item: (
                    item["node_id"],
                    item["capability_id"],
                    item["version"],
                    item["focus_reason"],
                ),
            ),
        }
        actual_output = {
            "proposal_reason": parsed_output["proposal_reason"],
            "selections": sorted(
                (_json_value(item) for item in parsed_output["selections"]),
                key=lambda item: (
                    item["node_id"],
                    item["capability_id"],
                    item["version"],
                    item["focus_reason"],
                ),
            ),
        }
        if _canonical(expected_output) != _canonical(actual_output):
            raise FocusedPlanError(
                "Focused proposal differs from its Provider structured output"
            )

    def _verify_review_provider_call(
        self,
        *,
        candidate: FocusedPlanCandidate,
        review_receipt: FocusedPlanReviewReceipt,
    ) -> None:
        provider_call_id = review_receipt.review_provider_call_id
        if provider_call_id is None:
            return
        try:
            provider_bundle = ProviderCallStore(self._runs_root).load(
                task_id=candidate.task_id,
                call_id=provider_call_id,
            )
        except ProviderCallStoreError as error:
            raise FocusedPlanError(
                "Focused review Provider call cannot be verified"
            ) from error
        parsed_output = provider_bundle.outcome.get("parsed_output")
        try:
            expected_input = _json_value(
                focused_plan_review_provider_input_payload(
                    candidate.focused_graph.to_dict(),
                    candidate.review_context(),
                )
            )
        except (TypeError, ValueError) as error:
            raise FocusedPlanError(
                "Focused review Provider input cannot be reconstructed"
            ) from error
        if (
            provider_bundle.receipt.status != "SUCCESS"
            or provider_bundle.receipt.provider != "OpenAI"
            or provider_bundle.receipt.operation
            != "focused_plan_scientific_review"
            or provider_bundle.receipt.call_id != provider_call_id
            or provider_bundle.request.get("input_payload") != expected_input
            or not isinstance(parsed_output, Mapping)
        ):
            raise FocusedPlanError(
                "Focused review is not bound to its exact successful Provider call"
            )
        self._validate_schema(
            parsed_output,
            "scientific_review_candidate.schema.json",
        )
        try:
            replayed_review = ScientificReviewer(
                _StaticReviewClient(parsed_output)
            ).review(candidate.focused_graph)
        except ScientificReviewError as error:
            raise FocusedPlanError(
                "Focused review Provider output cannot be replayed"
            ) from error
        if _canonical(replayed_review.to_dict()) != _canonical(
            review_receipt.scientific_review.to_dict()
        ):
            raise FocusedPlanError(
                "Focused review differs from its Provider structured output"
            )

    def _verify_source_bundle(
        self,
        *,
        bundle: TaskDecompositionBundle,
        graph: ResearchQuestionGraph,
        review: ScientificReview,
    ) -> None:
        if (
            _canonical(bundle.intent) != _canonical(graph.intent.to_dict())
            or _canonical(bundle.question_graph) != _canonical(graph.to_dict())
            or _canonical(bundle.scientific_review) != _canonical(review.to_dict())
        ):
            raise FocusedPlanError(
                "Typed focus sources do not match the immutable decomposition bundle"
            )
        if (
            review.graph_id != graph.graph_id
            or review.status is not ScientificReviewStatus.APPROVED
            or not review.can_proceed_to_capability_retrieval
        ):
            raise FocusedPlanError("Source decomposition requires an APPROVED review")

    def _verify_candidate_for_finalization(
        self,
        candidate: FocusedPlanCandidate,
    ) -> None:
        self._validate_schema(
            candidate.to_dict(),
            "focused_plan_candidate.schema.json",
        )
        self._validate_schema(
            candidate.focused_graph.to_dict(),
            "research_question_graph.schema.json",
        )
        expected_id = _content_id(
            "focused_candidate",
            candidate.to_dict(),
            blank_field="focused_plan_candidate_id",
        )
        if expected_id != candidate.focused_plan_candidate_id:
            raise FocusedPlanError("Focused candidate identity is invalid")
        host_source_binding = self._validate_host_source_binding(
            task_id=candidate.task_id,
            source_binding=candidate.host_model_action_source_binding,
        )
        if (candidate.schema_version == "1.2.0") != (
            host_source_binding is not None
        ):
            raise FocusedPlanError(
                "Focused candidate Host source version is inconsistent"
            )
        if host_source_binding is not None and (
            candidate.proposal_provider_call_id is not None
        ):
            raise FocusedPlanError(
                "Host focused candidate cannot bind a Provider call receipt"
            )
        if (
            candidate.registry_version != self._capability_registry.registry_version
            or candidate.selection_policy_registry_sha256
            != self._capability_registry.selection_policy_registry_sha256
            or candidate.playbook_registry_sha256
            != self._capability_registry.playbook_registry_sha256
        ):
            raise FocusedPlanError(
                "Capability, selection-policy, or Playbook Registry changed after "
                "focus proposal"
            )
        if (
            candidate.full_scope_claim
            or not candidate.omitted_scope_must_remain_visible
            or candidate.status != "SCIENTIFIC_REVIEW_REQUIRED"
            or candidate.next_stage != "FOCUSED_SCIENTIFIC_REVIEW"
            or candidate.can_build_plan
        ):
            raise FocusedPlanError("Focused candidate safety state is invalid")
        try:
            bundle = self._bundles.load(
                task_id=candidate.task_id,
                decomposition_bundle_id=candidate.source_decomposition_bundle_id,
            )
        except TaskDecompositionBundleStoreError as error:
            raise FocusedPlanError(str(error)) from error
        if (
            _canonical(bundle.artifact_index_artifact)
            != _canonical(candidate.source_decomposition_bundle_artifact)
            or bundle.intent.get("intent_id") != candidate.source_intent_id
            or bundle.question_graph.get("graph_id") != candidate.source_graph_id
            or bundle.scientific_review.get("review_id") != candidate.source_review_id
            or _canonical(bundle.intent)
            != _canonical(candidate.focused_graph.intent.to_dict())
        ):
            raise FocusedPlanError("Focused candidate source bundle binding is invalid")
        source_graph = _source_graph_for_retrieval(
            bundle.question_graph,
            intent=candidate.focused_graph.intent,
        )
        source_review = _source_review_for_retrieval(bundle.scientific_review)
        source_retrieval = CapabilityRetriever(self._capability_registry).retrieve(
            source_graph,
            source_review,
        )
        if candidate.source_retrieval_id != source_retrieval.retrieval_id:
            raise FocusedPlanError("Focused candidate source retrieval identity is invalid")
        self._verify_proposal_provider_call(
            task_id=candidate.task_id,
            provider_call_id=candidate.proposal_provider_call_id,
            proposed_by=candidate.proposed_by,
            proposal_reason=candidate.proposal_reason,
            source_graph=source_graph,
            source_review=source_review,
            source_retrieval=source_retrieval.to_dict(),
            selections=tuple(
                FocusCapabilitySelection(
                    node_id=item.node_id,
                    capability_id=item.capability_id,
                    version=item.version,
                    focus_reason=item.focus_reason,
                )
                for item in candidate.selections
            ),
        )
        source_match_by_node = {
            item.node_id: item for item in source_retrieval.node_matches
        }
        source_candidate_keys = {
            (match.node_id, item.capability_id, item.version)
            for match in source_retrieval.node_matches
            for item in match.candidates
        }

        source_nodes = {
            str(item["node_id"]): item for item in bundle.question_graph["nodes"]
        }
        partitions = {item.node_id: item for item in candidate.node_partitions}
        if len(partitions) != len(candidate.node_partitions) or set(partitions) != set(
            source_nodes
        ):
            raise FocusedPlanError("Focused candidate does not partition every source node")
        selections_by_node: dict[str, set[str]] = defaultdict(set)
        selection_reasons_by_node: dict[str, list[str]] = defaultdict(list)
        descriptors = {
            (item.capability_id, item.version): item
            for item in self._capability_registry.capabilities()
        }
        seen_selection_keys: set[tuple[str, str, str]] = set()
        seen_selection_classes: set[tuple[str, str]] = set()
        for selection in candidate.selections:
            if selection.node_id not in source_nodes:
                raise FocusedPlanError("Focused selection references an unknown source node")
            descriptor = descriptors.get((selection.capability_id, selection.version))
            if descriptor is None:
                raise FocusedPlanError("Focused selection is absent from Capability Registry")
            selection_key = (
                selection.node_id,
                selection.capability_id,
                selection.version,
            )
            selection_class_key = (selection.node_id, selection.capability_class)
            if (
                selection_key in seen_selection_keys
                or selection_class_key in seen_selection_classes
            ):
                raise FocusedPlanError("Focused candidate contains duplicate selections")
            seen_selection_keys.add(selection_key)
            seen_selection_classes.add(selection_class_key)
            if (
                not selection.focus_reason.strip()
                or selection_key not in source_candidate_keys
                or descriptor.capability_class != selection.capability_class
                or descriptor.maturity.value != selection.maturity
                or selection.capability_class
                not in source_nodes[selection.node_id][
                    "candidate_capability_classes"
                ]
            ):
                raise FocusedPlanError("Focused selection metadata is invalid")
            try:
                registration = self._workflow_registry.by_capability(
                    selection.capability_id,
                    selection.version,
                )
            except AnalysisWorkflowRegistryError as error:
                raise FocusedPlanError(
                    "Focused selection is absent from Plan Runtime"
                ) from error
            if registration.adapter != descriptor.adapter:
                raise FocusedPlanError(
                    "Focused selection adapter differs from Plan Runtime"
                )
            selections_by_node[selection.node_id].add(selection.capability_class)
            selection_reasons_by_node[selection.node_id].append(
                selection.focus_reason
            )
        for node_id, source_node in source_nodes.items():
            partition = partitions[node_id]
            selected = set(partition.selected_capability_classes)
            omitted = set(partition.omitted_capability_classes)
            requested = set(source_node["candidate_capability_classes"])
            retained_dependencies = set(partition.retained_dependency_node_ids)
            omitted_dependencies = set(partition.omitted_dependency_node_ids)
            source_dependencies = set(source_node["dependencies"])
            if (
                selected != selections_by_node.get(node_id, set())
                or selected & omitted
                or selected | omitted != requested
                or retained_dependencies & omitted_dependencies
                or retained_dependencies | omitted_dependencies != source_dependencies
            ):
                raise FocusedPlanError(
                    "Focused node partition does not match source classes/dependencies"
                )
            if (
                partition.disposition is FocusNodeDisposition.INCLUDED
            ) != bool(selected):
                raise FocusedPlanError(
                    "Focused node disposition does not match exact selections"
                )
            expected_retained = {
                str(dependency)
                for dependency in source_dependencies
                if bool(selected)
                and bool(selections_by_node.get(str(dependency), set()))
            }
            if retained_dependencies != expected_retained or partition.reason != (
                "Researcher-proposed exact Plan Runtime capability focus; "
                "unselected classes and dependencies remain uncompleted."
                if selected
                else "No exact Plan Runtime capability was selected for this "
                "source node; the node remains visible as uncompleted scope."
            ):
                raise FocusedPlanError("Focused node partition disposition is invalid")

        gap_keys = {(item.node_id, item.capability_class) for item in candidate.class_gaps}
        expected_gap_keys = {
            (node_id, class_id)
            for node_id, partition in partitions.items()
            for class_id in partition.omitted_capability_classes
        }
        if len(gap_keys) != len(candidate.class_gaps) or gap_keys != expected_gap_keys:
            raise FocusedPlanError("Focused candidate class-gap partition is incomplete")
        expected_class_gaps = self._class_gaps(
            source_graph=source_graph,
            match_by_node=source_match_by_node,
            selected_classes=selections_by_node,
        )
        if candidate.class_gaps != expected_class_gaps:
            raise FocusedPlanError(
                "Focused candidate class gaps differ from current source retrieval"
            )
        for gap in candidate.class_gaps:
            if (
                len(set(gap.candidate_capability_versions))
                != len(gap.candidate_capability_versions)
                or len(set(gap.rejected_capability_versions))
                != len(gap.rejected_capability_versions)
            ):
                raise FocusedPlanError("Focused candidate class-gap versions repeat")
            if (
                gap.reason_code is FocusClassGapReason.NO_REGISTERED_IMPLEMENTATION
                and (
                    gap.candidate_capability_versions
                    or gap.rejected_capability_versions
                )
            ):
                raise FocusedPlanError("Unregistered class gap lists a Capability")
            if (
                gap.reason_code is FocusClassGapReason.APPLICABLE_NOT_SELECTED
                and not gap.candidate_capability_versions
            ):
                raise FocusedPlanError("Applicable class gap lacks a candidate")
            if (
                gap.reason_code
                is FocusClassGapReason.REGISTERED_BUT_INAPPLICABLE
                and (
                    gap.candidate_capability_versions
                    or not gap.rejected_capability_versions
                )
            ):
                raise FocusedPlanError("Inapplicable class gap evidence is invalid")
        dependency_keys = {
            (item.source_node_id, item.dependency_node_id)
            for item in candidate.dependency_partitions
        }
        expected_dependency_keys = {
            (node_id, str(dependency))
            for node_id, node in source_nodes.items()
            for dependency in node["dependencies"]
        }
        if (
            len(dependency_keys) != len(candidate.dependency_partitions)
            or dependency_keys != expected_dependency_keys
        ):
            raise FocusedPlanError(
                "Focused candidate dependency partition is incomplete"
            )
        included_node_ids = {
            node_id
            for node_id, partition in partitions.items()
            if partition.disposition is FocusNodeDisposition.INCLUDED
        }
        for dependency in candidate.dependency_partitions:
            expected_retained = (
                dependency.source_node_id in included_node_ids
                and dependency.dependency_node_id in included_node_ids
            )
            if (
                dependency.disposition is FocusDependencyDisposition.RETAINED
            ) != expected_retained or dependency.reason != (
                "Both source nodes are included in the executable focus."
                if expected_retained
                else "At least one source node is outside the executable focus."
            ):
                raise FocusedPlanError(
                    "Focused dependency partition disposition is invalid"
                )
        focused_node_ids = {node.node_id for node in candidate.focused_graph.nodes}
        if focused_node_ids != included_node_ids:
            raise FocusedPlanError("Focused graph does not match included source nodes")
        expected_coverage = FocusCoverageBudget(
            source_question_node_count=len(source_nodes),
            included_question_node_count=len(included_node_ids),
            source_capability_class_count=sum(
                len(set(node["candidate_capability_classes"]))
                for node in source_nodes.values()
            ),
            selected_capability_class_count=len(seen_selection_classes),
            source_dependency_count=len(expected_dependency_keys),
            retained_dependency_count=sum(
                item.disposition is FocusDependencyDisposition.RETAINED
                for item in candidate.dependency_partitions
            ),
        )
        if candidate.coverage_budget != expected_coverage:
            raise FocusedPlanError("Focused candidate coverage budget is invalid")
        # The source-derived partition and gap checks above must remain before
        # graph-id verification because the id itself hashes candidate fields.
        expected_focused_graph_id = _focused_graph_id_from_candidate(candidate)
        if candidate.focused_graph.graph_id != expected_focused_graph_id:
            raise FocusedPlanError("Focused graph identity is invalid")
        expected_focused_graph = _expected_focused_graph_payload(
            source_graph=bundle.question_graph,
            focused_graph_id=expected_focused_graph_id,
            selections_by_node=selections_by_node,
            selection_reasons_by_node=selection_reasons_by_node,
            included_node_ids=included_node_ids,
        )
        if _canonical(candidate.focused_graph.to_dict()) != _canonical(
            expected_focused_graph
        ):
            raise FocusedPlanError(
                "Focused graph content differs from the immutable source projection"
            )

    @staticmethod
    def _class_gaps(
        *,
        source_graph: ResearchQuestionGraph,
        match_by_node: Mapping[str, Any],
        selected_classes: Mapping[str, set[str]],
    ) -> tuple[FocusClassGap, ...]:
        result: list[FocusClassGap] = []
        for node in source_graph.nodes:
            match = match_by_node[node.node_id]
            candidates_by_class: dict[str, list[str]] = defaultdict(list)
            rejected_by_class: dict[str, list[str]] = defaultdict(list)
            for candidate in match.candidates:
                candidates_by_class[candidate.capability_class].append(
                    f"{candidate.capability_id}@{candidate.version}"
                )
            for rejection in match.rejected_candidates:
                rejected_by_class[rejection.capability_class].append(
                    f"{rejection.capability_id}@{rejection.version}"
                )
            for class_id in sorted(set(node.candidate_capability_classes)):
                if class_id in selected_classes.get(node.node_id, set()):
                    continue
                if class_id in match.unmatched_classes:
                    reason = FocusClassGapReason.NO_REGISTERED_IMPLEMENTATION
                elif candidates_by_class[class_id]:
                    reason = FocusClassGapReason.APPLICABLE_NOT_SELECTED
                else:
                    reason = FocusClassGapReason.REGISTERED_BUT_INAPPLICABLE
                result.append(
                    FocusClassGap(
                        node_id=node.node_id,
                        capability_class=class_id,
                        reason_code=reason,
                        candidate_capability_versions=tuple(
                            sorted(candidates_by_class[class_id])
                        ),
                        rejected_capability_versions=tuple(
                            sorted(rejected_by_class[class_id])
                        ),
                    )
                )
        return tuple(
            sorted(result, key=lambda item: (item.node_id, item.capability_class))
        )

    @staticmethod
    def _dependency_partitions(
        *,
        source_graph: ResearchQuestionGraph,
        selected_nodes: set[str],
    ) -> tuple[FocusDependencyPartition, ...]:
        result = []
        for node in source_graph.nodes:
            for dependency in sorted(set(node.dependencies)):
                retained = node.node_id in selected_nodes and dependency in selected_nodes
                result.append(
                    FocusDependencyPartition(
                        source_node_id=node.node_id,
                        dependency_node_id=dependency,
                        disposition=(
                            FocusDependencyDisposition.RETAINED
                            if retained
                            else FocusDependencyDisposition.OMITTED
                        ),
                        reason=(
                            "Both source nodes are included in the executable focus."
                            if retained
                            else "At least one source node is outside the executable focus."
                        ),
                    )
                )
        return tuple(
            sorted(result, key=lambda item: (item.source_node_id, item.dependency_node_id))
        )

    @staticmethod
    def _node_partitions(
        *,
        source_graph: ResearchQuestionGraph,
        selected_nodes: set[str],
        selected_classes: Mapping[str, set[str]],
    ) -> tuple[FocusNodePartition, ...]:
        result = []
        for node in source_graph.nodes:
            included = node.node_id in selected_nodes
            retained_dependencies = tuple(
                sorted(
                    dependency
                    for dependency in set(node.dependencies)
                    if included and dependency in selected_nodes
                )
            )
            omitted_dependencies = tuple(
                sorted(set(node.dependencies) - set(retained_dependencies))
            )
            selected = tuple(sorted(selected_classes.get(node.node_id, set())))
            omitted = tuple(
                sorted(set(node.candidate_capability_classes) - set(selected))
            )
            result.append(
                FocusNodePartition(
                    node_id=node.node_id,
                    disposition=(
                        FocusNodeDisposition.INCLUDED
                        if included
                        else FocusNodeDisposition.EXCLUDED
                    ),
                    selected_capability_classes=selected,
                    omitted_capability_classes=omitted,
                    retained_dependency_node_ids=retained_dependencies,
                    omitted_dependency_node_ids=omitted_dependencies,
                    reason=(
                        "Researcher-proposed exact Plan Runtime capability focus; "
                        "unselected classes and dependencies remain uncompleted."
                        if included
                        else "No exact Plan Runtime capability was selected for this "
                        "source node; the node remains visible as uncompleted scope."
                    ),
                )
            )
        return tuple(sorted(result, key=lambda item: item.node_id))

    @staticmethod
    def _focused_graph(
        *,
        source_graph: ResearchQuestionGraph,
        focused_graph_id: str,
        resolved: tuple[ResolvedFocusSelection, ...],
        selected_nodes: set[str],
    ) -> ResearchQuestionGraph:
        classes_by_node: dict[str, list[str]] = defaultdict(list)
        reasons_by_node: dict[str, list[str]] = defaultdict(list)
        for item in resolved:
            classes_by_node[item.node_id].append(item.capability_class)
            reasons_by_node[item.node_id].append(item.focus_reason)
        nodes: list[ResearchQuestionNode] = []
        for node in source_graph.nodes:
            if node.node_id not in selected_nodes:
                continue
            retained_dependencies = tuple(
                dependency
                for dependency in node.dependencies
                if dependency in selected_nodes
            )
            nodes.append(
                replace(
                    node,
                    candidate_capability_classes=tuple(
                        sorted(set(classes_by_node[node.node_id]))
                    ),
                    dependencies=retained_dependencies,
                    selection_reason=(
                        f"{node.selection_reason} Focus reasons: "
                        + " | ".join(sorted(reasons_by_node[node.node_id]))
                        + ". Omitted source dependencies and classes remain in the "
                        "focus-provenance review packet."
                    ),
                )
            )
        edges = tuple(
            edge
            for edge in source_graph.edges
            if edge.source in selected_nodes and edge.target in selected_nodes
        )
        selected_playbook_ids = {node.source_playbook.playbook_id for node in nodes}
        return replace(
            source_graph,
            graph_id=focused_graph_id,
            status=GraphStatus.CANDIDATE,
            next_stage="SCIENTIFIC_REVIEW",
            selected_playbooks=tuple(
                item
                for item in source_graph.selected_playbooks
                if item.playbook_id in selected_playbook_ids
            ),
            nodes=tuple(nodes),
            edges=tuple(
                QuestionGraphEdge(
                    source=edge.source,
                    target=edge.target,
                    relation=edge.relation,
                )
                for edge in edges
            ),
            clarification_questions=(),
            validation_results=tuple(
                item
                for item in source_graph.validation_results
                if item.node_id is None or item.node_id in selected_nodes
            ),
            warnings=tuple(
                dict.fromkeys(
                    (
                        *source_graph.warnings,
                        "This is an executable focus, not the full reviewed research scope.",
                        (
                            "All omitted nodes, classes, and dependencies require explicit "
                            "second review and researcher acknowledgement."
                        ),
                    )
                )
            ),
            requires_scientific_review=True,
        )

    def _validate_schema(self, payload: Mapping[str, Any], name: str) -> None:
        try:
            schema = json.loads((self._schema_root / name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(_json_value(payload))
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise FocusedPlanError(f"Focused-plan payload failed schema: {name}") from error


def focused_plan_compilation_result_from_payloads(
    *,
    candidate_payload: Mapping[str, Any],
    review_receipt_payload: Mapping[str, Any],
    researcher_decision_payload: Mapping[str, Any],
    plan_payload: Mapping[str, Any],
    manifest_payload: Mapping[str, Any],
) -> FocusedPlanCompilationResult:
    """Rebuild one compilation result without coercing or dropping JSON fields."""

    try:
        focused_graph = research_question_graph_from_payload(
            _mapping_value(candidate_payload, "focused_graph")
        )
        candidate = FocusedPlanCandidate(
            schema_version=str(candidate_payload["schema_version"]),
            focused_plan_candidate_id=str(
                candidate_payload["focused_plan_candidate_id"]
            ),
            task_id=str(candidate_payload["task_id"]),
            proposed_by=str(candidate_payload["proposed_by"]),
            proposal_reason=str(candidate_payload["proposal_reason"]),
            source_decomposition_bundle_id=str(
                candidate_payload["source_decomposition_bundle_id"]
            ),
            source_decomposition_bundle_artifact=dict(
                _mapping_value(
                    candidate_payload,
                    "source_decomposition_bundle_artifact",
                )
            ),
            source_intent_id=str(candidate_payload["source_intent_id"]),
            source_graph_id=str(candidate_payload["source_graph_id"]),
            source_review_id=str(candidate_payload["source_review_id"]),
            source_retrieval_id=str(candidate_payload["source_retrieval_id"]),
            registry_version=str(candidate_payload["registry_version"]),
            selection_policy_registry_sha256=str(
                candidate_payload["selection_policy_registry_sha256"]
            ),
            playbook_registry_sha256=str(
                candidate_payload["playbook_registry_sha256"]
            ),
            focused_graph=focused_graph,
            selections=tuple(
                ResolvedFocusSelection(
                    node_id=str(item["node_id"]),
                    capability_class=str(item["capability_class"]),
                    capability_id=str(item["capability_id"]),
                    version=str(item["version"]),
                    maturity=str(item["maturity"]),
                    focus_reason=str(item["focus_reason"]),
                )
                for item in candidate_payload["selections"]
            ),
            node_partitions=tuple(
                FocusNodePartition(
                    node_id=str(item["node_id"]),
                    disposition=FocusNodeDisposition(str(item["disposition"])),
                    selected_capability_classes=tuple(
                        str(value)
                        for value in item["selected_capability_classes"]
                    ),
                    omitted_capability_classes=tuple(
                        str(value)
                        for value in item["omitted_capability_classes"]
                    ),
                    retained_dependency_node_ids=tuple(
                        str(value)
                        for value in item["retained_dependency_node_ids"]
                    ),
                    omitted_dependency_node_ids=tuple(
                        str(value)
                        for value in item["omitted_dependency_node_ids"]
                    ),
                    reason=str(item["reason"]),
                )
                for item in candidate_payload["node_partitions"]
            ),
            class_gaps=tuple(
                FocusClassGap(
                    node_id=str(item["node_id"]),
                    capability_class=str(item["capability_class"]),
                    reason_code=FocusClassGapReason(str(item["reason_code"])),
                    candidate_capability_versions=tuple(
                        str(value)
                        for value in item["candidate_capability_versions"]
                    ),
                    rejected_capability_versions=tuple(
                        str(value)
                        for value in item["rejected_capability_versions"]
                    ),
                )
                for item in candidate_payload["class_gaps"]
            ),
            dependency_partitions=tuple(
                FocusDependencyPartition(
                    source_node_id=str(item["source_node_id"]),
                    dependency_node_id=str(item["dependency_node_id"]),
                    disposition=FocusDependencyDisposition(
                        str(item["disposition"])
                    ),
                    reason=str(item["reason"]),
                )
                for item in candidate_payload["dependency_partitions"]
            ),
            coverage_budget=FocusCoverageBudget(
                source_question_node_count=int(
                    candidate_payload["coverage_budget"][
                        "source_question_node_count"
                    ]
                ),
                included_question_node_count=int(
                    candidate_payload["coverage_budget"][
                        "included_question_node_count"
                    ]
                ),
                source_capability_class_count=int(
                    candidate_payload["coverage_budget"][
                        "source_capability_class_count"
                    ]
                ),
                selected_capability_class_count=int(
                    candidate_payload["coverage_budget"][
                        "selected_capability_class_count"
                    ]
                ),
                source_dependency_count=int(
                    candidate_payload["coverage_budget"][
                        "source_dependency_count"
                    ]
                ),
                retained_dependency_count=int(
                    candidate_payload["coverage_budget"][
                        "retained_dependency_count"
                    ]
                ),
            ),
            full_scope_claim=bool(candidate_payload["full_scope_claim"]),
            omitted_scope_must_remain_visible=bool(
                candidate_payload["omitted_scope_must_remain_visible"]
            ),
            status=str(candidate_payload["status"]),
            next_stage=str(candidate_payload["next_stage"]),
            can_build_plan=bool(candidate_payload["can_build_plan"]),
            proposal_provider_call_id=(
                str(candidate_payload["proposal_provider_call_id"])
                if "proposal_provider_call_id" in candidate_payload
                else None
            ),
            host_model_action_source_binding=(
                dict(
                    _mapping_value(
                        candidate_payload,
                        "host_model_action_source_binding",
                    )
                )
                if candidate_payload["schema_version"] == "1.2.0"
                else None
            ),
        )

        scientific_review = scientific_review_from_payload(
            _mapping_value(review_receipt_payload, "scientific_review")
        )
        review_receipt = FocusedPlanReviewReceipt(
            schema_version=str(review_receipt_payload["schema_version"]),
            focused_plan_review_receipt_id=str(
                review_receipt_payload["focused_plan_review_receipt_id"]
            ),
            focused_plan_candidate_id=str(
                review_receipt_payload["focused_plan_candidate_id"]
            ),
            focused_graph_id=str(review_receipt_payload["focused_graph_id"]),
            review_packet_sha256=str(
                review_receipt_payload["review_packet_sha256"]
            ),
            scientific_review=scientific_review,
            review_provider_call_id=(
                str(review_receipt_payload["review_provider_call_id"])
                if "review_provider_call_id" in review_receipt_payload
                else None
            ),
            host_model_action_source_binding=(
                dict(
                    _mapping_value(
                        review_receipt_payload,
                        "host_model_action_source_binding",
                    )
                )
                if review_receipt_payload["schema_version"] == "1.2.0"
                else None
            ),
        )
        researcher_decision = FocusedPlanResearcherDecision(
            schema_version=str(researcher_decision_payload["schema_version"]),
            focused_plan_researcher_decision_id=str(
                researcher_decision_payload[
                    "focused_plan_researcher_decision_id"
                ]
            ),
            focused_plan_candidate_id=str(
                researcher_decision_payload["focused_plan_candidate_id"]
            ),
            focused_plan_review_receipt_id=str(
                researcher_decision_payload["focused_plan_review_receipt_id"]
            ),
            action=FocusedExecutionDecisionAction(
                str(researcher_decision_payload["action"])
            ),
            researcher_id=str(researcher_decision_payload["researcher_id"]),
            decision_reason=str(researcher_decision_payload["decision_reason"]),
            reviewed_all_node_exclusions=bool(
                researcher_decision_payload["reviewed_all_node_exclusions"]
            ),
            reviewed_all_capability_class_gaps=bool(
                researcher_decision_payload[
                    "reviewed_all_capability_class_gaps"
                ]
            ),
            reviewed_all_dependency_omissions=bool(
                researcher_decision_payload[
                    "reviewed_all_dependency_omissions"
                ]
            ),
            confirms_full_scope_claim_false=bool(
                researcher_decision_payload["confirms_full_scope_claim_false"]
            ),
            confirms_omitted_scope_remains_uncompleted=bool(
                researcher_decision_payload[
                    "confirms_omitted_scope_remains_uncompleted"
                ]
            ),
            approved_experimental_capabilities=tuple(
                str(item)
                for item in researcher_decision_payload[
                    "approved_experimental_capabilities"
                ]
            ),
            decided_at_utc=str(researcher_decision_payload["decided_at_utc"]),
        )
        plan = ResearchPlanGraph.from_dict(dict(plan_payload))
        manifest = FocusedPlanCompilationManifest(
            schema_version=str(manifest_payload["schema_version"]),
            focused_plan_compilation_id=str(
                manifest_payload["focused_plan_compilation_id"]
            ),
            task_id=str(manifest_payload["task_id"]),
            focused_plan_candidate_id=str(
                manifest_payload["focused_plan_candidate_id"]
            ),
            focused_plan_review_receipt_id=str(
                manifest_payload["focused_plan_review_receipt_id"]
            ),
            focused_plan_researcher_decision_id=str(
                manifest_payload["focused_plan_researcher_decision_id"]
            ),
            source_decomposition_bundle_id=str(
                manifest_payload["source_decomposition_bundle_id"]
            ),
            source_graph_id=str(manifest_payload["source_graph_id"]),
            focused_graph_id=str(manifest_payload["focused_graph_id"]),
            focused_review_id=str(manifest_payload["focused_review_id"]),
            plan_id=str(manifest_payload["plan_id"]),
            registry_version=str(manifest_payload["registry_version"]),
            selection_policy_registry_sha256=str(
                manifest_payload["selection_policy_registry_sha256"]
            ),
            playbook_registry_sha256=str(
                manifest_payload["playbook_registry_sha256"]
            ),
            e2n_scope_seed=tuple(
                FocusedDeliveryScopeSeedItem(
                    source_question_node_id=str(
                        item["source_question_node_id"]
                    ),
                    priority=str(item["priority"]),
                    delivery_scope_disposition=FocusNodeDisposition(
                        str(item["delivery_scope_disposition"])
                    ),
                    execution_focus_disposition=FocusNodeDisposition(
                        str(item["execution_focus_disposition"])
                    ),
                    coverage_state=FocusCoverageState(
                        str(item["coverage_state"])
                    ),
                    delivery_scope_reason=str(item["delivery_scope_reason"]),
                    execution_focus_reason=str(item["execution_focus_reason"]),
                    included_capability_classes=tuple(
                        str(value)
                        for value in item["included_capability_classes"]
                    ),
                    excluded_capability_classes=tuple(
                        str(value)
                        for value in item["excluded_capability_classes"]
                    ),
                )
                for item in manifest_payload["e2n_scope_seed"]
            ),
            full_scope_claim=bool(manifest_payload["full_scope_claim"]),
            omitted_scope_must_remain_visible=bool(
                manifest_payload["omitted_scope_must_remain_visible"]
            ),
            status=str(manifest_payload["status"]),
            next_stage=str(manifest_payload["next_stage"]),
            can_execute=bool(manifest_payload["can_execute"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise FocusedPlanError(
            "Focused compilation payload cannot be reconstructed"
        ) from error

    result = FocusedPlanCompilationResult(
        candidate=candidate,
        review_receipt=review_receipt,
        researcher_decision=researcher_decision,
        plan=plan,
        manifest=manifest,
    )
    round_trips = (
        (candidate_payload, candidate.to_dict()),
        (review_receipt_payload, review_receipt.to_dict()),
        (researcher_decision_payload, researcher_decision.to_dict()),
        (plan_payload, plan.to_dict()),
        (manifest_payload, manifest.to_dict()),
    )
    if any(_canonical(source) != _canonical(rebuilt) for source, rebuilt in round_trips):
        raise FocusedPlanError(
            "Focused compilation reconstruction changed or dropped a field"
        )
    return result


def _content_id(prefix: str, payload: Mapping[str, Any], *, blank_field: str) -> str:
    normalized = dict(_json_value(payload))
    normalized[blank_field] = ""
    return f"{prefix}_{hashlib.sha256(_canonical(normalized)).hexdigest()[:16]}"


def _focused_review_request(candidate: FocusedPlanCandidate) -> dict[str, Any]:
    try:
        base = ScientificReviewer().build_model_request(candidate.focused_graph)
    except ScientificReviewError as error:
        raise FocusedPlanError(
            "Focused graph cannot enter independent scientific review"
        ) from error
    try:
        return focused_plan_review_request_payload(
            _mapping_value(base, "research_question_graph"),
            candidate.review_context(),
        )
    except (TypeError, ValueError) as error:
        raise FocusedPlanError(
            "Focused review provenance packet is invalid"
        ) from error


def _legacy_focused_review_request(
    candidate: FocusedPlanCandidate,
) -> dict[str, Any]:
    """Recreate the v1.0 packet used before focused-review rules were added."""

    try:
        base = ScientificReviewer().build_model_request(candidate.focused_graph)
    except ScientificReviewError as error:
        raise FocusedPlanError(
            "Legacy focused graph cannot enter scientific review"
        ) from error
    return {**base, "focus_provenance": candidate.review_context()}


def _focused_graph_id_from_candidate(candidate: FocusedPlanCandidate) -> str:
    focus_key = {
        "task_id": candidate.task_id,
        "source_decomposition_bundle_id": (
            candidate.source_decomposition_bundle_id
        ),
        "source_graph_id": candidate.source_graph_id,
        "source_review_id": candidate.source_review_id,
        "source_retrieval_id": candidate.source_retrieval_id,
        "registry_version": candidate.registry_version,
        "selection_policy_registry_sha256": (
            candidate.selection_policy_registry_sha256
        ),
        "playbook_registry_sha256": candidate.playbook_registry_sha256,
        "selections": [
            _json_value(asdict(item)) for item in candidate.selections
        ],
        "node_partitions": [
            _json_value(asdict(item)) for item in candidate.node_partitions
        ],
        "class_gaps": [
            _json_value(asdict(item)) for item in candidate.class_gaps
        ],
        "dependency_partitions": [
            _json_value(asdict(item)) for item in candidate.dependency_partitions
        ],
    }
    if candidate.host_model_action_source_binding is not None:
        focus_key["host_model_action_source_binding"] = (
            candidate.host_model_action_source_binding
        )
    return f"rqg_{hashlib.sha256(_canonical(focus_key)).hexdigest()[:16]}"


def _mapping_value(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload[key]
    if not isinstance(value, Mapping):
        raise TypeError(f"Focused compilation field must be an object: {key}")
    return value


def _strict_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str) or not value.strip():
        raise FocusedPlanError(f"Focused-plan field must be a non-empty string: {key}")
    return value.strip()


def _research_intent_from_payload(payload: Mapping[str, Any]) -> ResearchIntent:
    context_payload = _mapping_value(payload, "context")

    def context_value(name: str) -> ContextValue:
        item = _mapping_value(context_payload, name)
        return ContextValue(
            values=tuple(str(value) for value in item["values"]),
            status=InformationStatus(str(item["status"])),
            evidence=tuple(str(value) for value in item["evidence"]),
        )

    return ResearchIntent(
        schema_version=str(payload["schema_version"]),
        intent_id=str(payload["intent_id"]),
        raw_text=str(payload["raw_text"]),
        normalized_text=str(payload["normalized_text"]),
        language=str(payload["language"]),
        source=DecompositionSource(str(payload["source"])),
        confidence=payload["confidence"],
        task_mode=str(payload["task_mode"]),
        subjects=tuple(
            ResearchSubject(
                input_name=str(item["input_name"]),
                subject_type=str(item["subject_type"]),
                normalized_name=str(item["normalized_name"]),
                identity_status=str(item["identity_status"]),
            )
            for item in payload["subjects"]
        ),
        question_types=tuple(str(item) for item in payload["question_types"]),
        context=ProstateCancerContext(
            disease=context_value("disease"),
            disease_stage=context_value("disease_stage"),
            subtype=context_value("subtype"),
            specimen_site=context_value("specimen_site"),
            treatment_context=context_value("treatment_context"),
            species_model=context_value("species_model"),
            comparator=context_value("comparator"),
            clinical_endpoint=context_value("clinical_endpoint"),
            time_origin=context_value("time_origin"),
            analysis_unit=context_value("analysis_unit"),
            data_modality=context_value("data_modality"),
            biological_compartment=context_value("biological_compartment"),
        ),
        desired_outputs=tuple(str(item) for item in payload["desired_outputs"]),
        constraints=tuple(str(item) for item in payload["constraints"]),
        critical_ambiguities=tuple(
            CriticalAmbiguity(
                field=str(item["field"]),
                reason=str(item["reason"]),
                question=str(item["question"]),
            )
            for item in payload["critical_ambiguities"]
        ),
        notes=tuple(str(item) for item in payload["notes"]),
    )


def research_question_graph_from_payload(
    payload: Mapping[str, Any],
) -> ResearchQuestionGraph:
    """Rebuild a ResearchQuestionGraph without coercing or dropping JSON fields."""

    intent = _research_intent_from_payload(_mapping_value(payload, "intent"))
    graph = _source_graph_for_retrieval(payload, intent=intent)
    if _canonical(graph.to_dict()) != _canonical(payload):
        raise FocusedPlanError(
            "Focused ResearchQuestionGraph reconstruction changed a field"
        )
    return graph


def scientific_review_from_payload(
    payload: Mapping[str, Any],
) -> ScientificReview:
    """Rebuild a ScientificReview without coercing or dropping JSON fields."""

    review = ScientificReview(
        schema_version=str(payload["schema_version"]),
        review_id=str(payload["review_id"]),
        graph_id=str(payload["graph_id"]),
        status=ScientificReviewStatus(str(payload["status"])),
        next_stage=str(payload["next_stage"]),
        source=ScientificReviewSource(str(payload["source"])),
        dimension_results=tuple(
            ReviewDimensionResult(
                dimension=str(item["dimension"]),
                verdict=ReviewVerdict(str(item["verdict"])),
                rationale=str(item["rationale"]),
                affected_node_ids=tuple(
                    str(value) for value in item["affected_node_ids"]
                ),
            )
            for item in payload["dimension_results"]
        ),
        node_reviews=tuple(
            NodeReview(
                node_id=str(item["node_id"]),
                verdict=NodeReviewVerdict(str(item["verdict"])),
                rationale=str(item["rationale"]),
                revised_question=(
                    None
                    if item["revised_question"] is None
                    else str(item["revised_question"])
                ),
            )
            for item in payload["node_reviews"]
        ),
        missing_questions=tuple(
            MissingQuestion(
                axis=str(item["axis"]),
                question=str(item["question"]),
                rationale=str(item["rationale"]),
                priority=MissingQuestionPriority(str(item["priority"])),
            )
            for item in payload["missing_questions"]
        ),
        clarification_questions=tuple(
            str(item) for item in payload["clarification_questions"]
        ),
        critical_issues=tuple(str(item) for item in payload["critical_issues"]),
        warnings=tuple(str(item) for item in payload["warnings"]),
        revision_instructions=tuple(
            str(item) for item in payload["revision_instructions"]
        ),
        summary=str(payload["summary"]),
        deterministic_validation_results=tuple(
            ValidationResult(
                code=str(item["code"]),
                severity=ValidationSeverity(str(item["severity"])),
                message=str(item["message"]),
                node_id=(
                    None if item["node_id"] is None else str(item["node_id"])
                ),
            )
            for item in payload["deterministic_validation_results"]
        ),
        can_proceed_to_capability_retrieval=bool(
            payload["can_proceed_to_capability_retrieval"]
        ),
    )
    if _canonical(review.to_dict()) != _canonical(payload):
        raise FocusedPlanError(
            "Focused ScientificReview reconstruction changed a field"
        )
    return review


def focused_plan_review_receipt_from_payload(
    payload: Mapping[str, Any],
) -> FocusedPlanReviewReceipt:
    """Rebuild a focused review receipt without coercing or dropping fields."""

    try:
        review = scientific_review_from_payload(
            _mapping_value(payload, "scientific_review")
        )
        receipt = FocusedPlanReviewReceipt(
            schema_version=_strict_string(payload, "schema_version"),
            focused_plan_review_receipt_id=_strict_string(
                payload,
                "focused_plan_review_receipt_id",
            ),
            focused_plan_candidate_id=_strict_string(
                payload,
                "focused_plan_candidate_id",
            ),
            focused_graph_id=_strict_string(payload, "focused_graph_id"),
            review_packet_sha256=_strict_string(
                payload,
                "review_packet_sha256",
            ),
            scientific_review=review,
            review_provider_call_id=(
                _strict_string(payload, "review_provider_call_id")
                if _strict_string(payload, "schema_version") == "1.1.0"
                else None
            ),
            host_model_action_source_binding=(
                dict(
                    _mapping_value(
                        payload,
                        "host_model_action_source_binding",
                    )
                )
                if _strict_string(payload, "schema_version") == "1.2.0"
                else None
            ),
        )
    except FocusedPlanError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise FocusedPlanError(
            "Focused review receipt payload cannot be reconstructed"
        ) from error
    if _canonical(receipt.to_dict()) != _canonical(payload):
        raise FocusedPlanError(
            "Focused review receipt reconstruction changed or dropped a field"
        )
    return receipt


def _source_graph_for_retrieval(
    payload: Mapping[str, Any],
    *,
    intent: ResearchIntent,
) -> ResearchQuestionGraph:
    try:
        selected_playbooks = tuple(
            PlaybookReference(
                playbook_id=str(item["playbook_id"]),
                version=str(item["version"]),
                status=str(item["status"]),
            )
            for item in payload["selected_playbooks"]
        )
        nodes = tuple(
            ResearchQuestionNode(
                node_id=str(item["node_id"]),
                axis=str(item["axis"]),
                question=str(item["question"]),
                why_included=str(item["why_included"]),
                selection_reason=str(item["selection_reason"]),
                priority=int(item["priority"]),
                source_playbook=PlaybookReference(
                    playbook_id=str(item["source_playbook"]["playbook_id"]),
                    version=str(item["source_playbook"]["version"]),
                    status=str(item["source_playbook"]["status"]),
                ),
                evidence_needs=tuple(str(value) for value in item["evidence_needs"]),
                candidate_capability_classes=tuple(
                    str(value) for value in item["candidate_capability_classes"]
                ),
                pca_context_requirements=tuple(
                    str(value) for value in item["pca_context_requirements"]
                ),
                dependencies=tuple(str(value) for value in item["dependencies"]),
                ambiguity_gates=tuple(
                    str(value) for value in item["ambiguity_gates"]
                ),
                skip_conditions=tuple(
                    str(value) for value in item["skip_conditions"]
                ),
                stop_conditions=tuple(
                    str(value) for value in item["stop_conditions"]
                ),
                allowed_claim_level=str(item["allowed_claim_level"]),
                status=str(item["status"]),
            )
            for item in payload["nodes"]
        )
        edges = tuple(
            QuestionGraphEdge(
                source=str(item["source"]),
                target=str(item["target"]),
                relation=str(item["relation"]),
            )
            for item in payload["edges"]
        )
        validation_results = tuple(
            ValidationResult(
                code=str(item["code"]),
                severity=ValidationSeverity(str(item["severity"])),
                message=str(item["message"]),
                node_id=(
                    None if item.get("node_id") is None else str(item["node_id"])
                ),
            )
            for item in payload["validation_results"]
        )
        return ResearchQuestionGraph(
            schema_version=str(payload["schema_version"]),
            graph_id=str(payload["graph_id"]),
            status=GraphStatus(str(payload["status"])),
            next_stage=str(payload["next_stage"]),
            intent=intent,
            selected_playbooks=selected_playbooks,
            nodes=nodes,
            edges=edges,
            clarification_questions=tuple(
                str(value) for value in payload["clarification_questions"]
            ),
            validation_results=validation_results,
            warnings=tuple(str(value) for value in payload["warnings"]),
            source=DecompositionSource(str(payload["source"])),
            requires_scientific_review=bool(
                payload["requires_scientific_review"]
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise FocusedPlanError(
            "Immutable source graph cannot be reconstructed for retrieval"
        ) from error


def _source_review_for_retrieval(payload: Mapping[str, Any]) -> ScientificReview:
    """Rebuild the fields CapabilityRetriever v1 reads from an approved review."""
    try:
        return ScientificReview(
            schema_version=str(payload["schema_version"]),
            review_id=str(payload["review_id"]),
            graph_id=str(payload["graph_id"]),
            status=ScientificReviewStatus(str(payload["status"])),
            next_stage=str(payload["next_stage"]),
            source=ScientificReviewSource(str(payload["source"])),
            dimension_results=(),
            node_reviews=(),
            missing_questions=(),
            clarification_questions=tuple(
                str(value) for value in payload["clarification_questions"]
            ),
            critical_issues=tuple(str(value) for value in payload["critical_issues"]),
            warnings=tuple(str(value) for value in payload["warnings"]),
            revision_instructions=tuple(
                str(value) for value in payload["revision_instructions"]
            ),
            summary=str(payload["summary"]),
            deterministic_validation_results=(),
            can_proceed_to_capability_retrieval=bool(
                payload["can_proceed_to_capability_retrieval"]
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise FocusedPlanError(
            "Immutable source review cannot be reconstructed for retrieval"
        ) from error


def _expected_focused_graph_payload(
    *,
    source_graph: Mapping[str, Any],
    focused_graph_id: str,
    selections_by_node: Mapping[str, set[str]],
    selection_reasons_by_node: Mapping[str, list[str]],
    included_node_ids: set[str],
) -> dict[str, Any]:
    result = dict(_json_value(source_graph))
    focused_nodes: list[dict[str, Any]] = []
    selected_playbook_ids: set[str] = set()
    for source_node in source_graph["nodes"]:
        node_id = str(source_node["node_id"])
        if node_id not in included_node_ids:
            continue
        node = dict(_json_value(source_node))
        node["candidate_capability_classes"] = sorted(
            selections_by_node[node_id]
        )
        node["dependencies"] = [
            dependency
            for dependency in source_node["dependencies"]
            if dependency in included_node_ids
        ]
        node["selection_reason"] = (
            f"{source_node['selection_reason']} Focus reasons: "
            + " | ".join(sorted(selection_reasons_by_node[node_id]))
            + ". Omitted source dependencies and classes remain in the "
            "focus-provenance review packet."
        )
        focused_nodes.append(node)
        selected_playbook_ids.add(
            str(source_node["source_playbook"]["playbook_id"])
        )
    result.update(
        {
            "graph_id": focused_graph_id,
            "status": GraphStatus.CANDIDATE.value,
            "next_stage": "SCIENTIFIC_REVIEW",
            "selected_playbooks": [
                item
                for item in source_graph["selected_playbooks"]
                if item["playbook_id"] in selected_playbook_ids
            ],
            "nodes": focused_nodes,
            "edges": [
                item
                for item in source_graph["edges"]
                if item["source"] in included_node_ids
                and item["target"] in included_node_ids
            ],
            "clarification_questions": [],
            "validation_results": [
                item
                for item in source_graph["validation_results"]
                if item.get("node_id") is None
                or item["node_id"] in included_node_ids
            ],
            "warnings": list(
                dict.fromkeys(
                    (
                        *source_graph["warnings"],
                        "This is an executable focus, not the full reviewed research scope.",
                        (
                            "All omitted nodes, classes, and dependencies require "
                            "explicit second review and researcher acknowledgement."
                        ),
                    )
                )
            ),
            "requires_scientific_review": True,
        }
    )
    return result


def _sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _canonical(payload: Any) -> bytes:
    return json.dumps(
        _json_value(payload),
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _json_value(value: Any) -> Any:
    return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=False))


def _utc_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise FocusedPlanError("Focused-plan clock must return a timezone-aware datetime")
    return value.astimezone(UTC).isoformat()
