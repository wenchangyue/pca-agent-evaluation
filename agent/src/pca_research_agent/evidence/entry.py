"""Deterministic eligibility for prospective Evidence Runtime entry.

This module performs identity and policy checks only.  It must not construct an
Evidence adapter, read credentials, or perform network work.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from pca_research_agent.capabilities.models import CapabilityRetrievalResult
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.execution_constraints import (
    blocking_execution_constraints,
    capability_execution_scope,
    normalize_execution_constraints,
)
from pca_research_agent.decomposition.models import ResearchQuestionGraph
from pca_research_agent.decomposition.store import TaskDecompositionBundle
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
from pca_research_agent.evidence.provenance import (
    PUBMED_CITATION_CAPABILITY,
    PUBMED_SEARCH_CAPABILITY,
    capability_descriptor_sha256,
    capability_descriptor_snapshot,
    pubmed_search_execution_request,
    question_node_authorizes_evidence_lane,
)
from pca_research_agent.evidence.runtime_registry import (
    EvidenceOperationKind,
    EvidenceRuntimeRegistration,
    EvidenceRuntimeRegistry,
)
from pca_research_agent.review.models import ScientificReview, ScientificReviewStatus
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

_MAX_QUERY_LENGTH = 4096
_UNSAFE_QUERY_PATTERN = re.compile(
    r"(?:ncbi[_-]?(?:api[_-]?key|email)|api[_-]?key|authorization\s*:|"
    r"bearer\s+[a-z0-9._~-]+|file://|(?:/Users|/home)/|[A-Za-z]:[\\/])",
    re.IGNORECASE,
)
EVIDENCE_ENTRY_REVIEW_DIMENSIONS = (
    "question_alignment",
    "entity_and_pca_context_integrity",
    "query_recall_precision_balance",
    "de_novo_vs_treatment_emergent_separation",
    "claim_boundary_preservation",
    "omission_transparency",
    "network_scope_proportionality",
)


class EvidenceEntryEligibilityError(ValueError):
    """Raised when prospective Evidence eligibility cannot be proven."""


class EvidenceEntryCandidateError(ValueError):
    """Raised when a proposed Evidence entry violates its frozen source."""


class EvidenceEntryReviewError(ValueError):
    """Raised when a dedicated Evidence-entry review is malformed."""


class EvidenceEntryReviewVerdict(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class EvidenceEntryReviewStatus(StrEnum):
    APPROVED = "APPROVED"
    REVISION_REQUIRED = "REVISION_REQUIRED"
    BLOCKED = "BLOCKED"


class EvidenceEntryReviewIndependence(StrEnum):
    SAME_SESSION_NOT_INDEPENDENT = "SAME_SESSION_NOT_INDEPENDENT"
    SEPARATE_CALL_SELF_ASSERTED = "SEPARATE_CALL_SELF_ASSERTED"
    DISTINCT_EXECUTOR_SELF_ASSERTED = "DISTINCT_EXECUTOR_SELF_ASSERTED"


@dataclass(frozen=True, slots=True)
class EvidenceEntryEligibleLane:
    """One approved question node with an exact Search-to-Citation lane."""

    node_id: str
    node_snapshot: dict[str, Any]
    node_sha256: str
    ordered_operations: tuple[EvidenceOperationKind, ...]
    search_registration: EvidenceRuntimeRegistration
    citation_registration: EvidenceRuntimeRegistration
    declared_execution_constraints: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ordered_operations"] = [item.value for item in self.ordered_operations]
        for key in ("search_registration", "citation_registration"):
            registration = payload[key]
            registration["operation_kind"] = registration["operation_kind"].value
            predecessor = registration["predecessor_operation_kind"]
            registration["predecessor_operation_kind"] = (
                predecessor.value if predecessor is not None else None
            )
        return payload


@dataclass(frozen=True, slots=True)
class EvidenceEntryCandidate:
    schema_version: str
    candidate_id: str
    task_id: str
    control_session_id: str
    action_key_sha256: str
    model_executor_identity_sha256: str
    source_decomposition_bundle_id: str
    source_decomposition_bundle_artifact: dict[str, Any]
    source_intent_id: str
    research_question_graph_id: str
    scientific_review_id: str
    capability_retrieval_id: str
    capability_retrieval_sha256: str
    capability_registry_sha256: str
    selection_policy_registry_sha256: str
    playbook_registry_sha256: str
    evidence_runtime_registry_sha256: str
    selected_question_node: dict[str, Any]
    selected_question_node_sha256: str
    search_registration: dict[str, Any]
    citation_registration: dict[str, Any]
    search_descriptor_snapshot: dict[str, Any]
    search_descriptor_sha256: str
    citation_descriptor_snapshot: dict[str, Any]
    citation_descriptor_sha256: str
    ordered_lane: tuple[str, ...]
    query: str
    retmax: int
    sort: str
    query_rationale: str
    entity_query_clause: str
    included_concepts: tuple[str, ...]
    explicit_exclusions: tuple[str, ...]
    unresolved_context_snapshot: dict[str, Any]
    unresolved_context_handling: str
    visible_omissions: dict[str, Any]
    declared_execution_constraints: tuple[str, ...]
    full_scope_claim: bool
    network_execution_authorized: bool
    host_model_action_source_binding: dict[str, Any]
    question_bound_pubmed_search_request: dict[str, Any]
    pubmed_search_execution_request: dict[str, Any]
    execution_request_sha256: str
    candidate_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvidenceEntryReviewDimension:
    dimension: str
    verdict: EvidenceEntryReviewVerdict
    rationale: str


@dataclass(frozen=True, slots=True)
class EvidenceEntryScientificReview:
    schema_version: str
    review_id: str
    candidate_id: str
    candidate_sha256: str
    status: EvidenceEntryReviewStatus
    dimension_results: tuple[EvidenceEntryReviewDimension, ...]
    critical_issues: tuple[str, ...]
    warnings: tuple[str, ...]
    revision_instructions: tuple[str, ...]
    summary: str
    reviewer_session_id: str
    reviewer_model_executor_identity_sha256: str
    independence: EvidenceEntryReviewIndependence
    can_enter_researcher_decision: bool
    review_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evidence_entry_runtime_eligible_lanes(
    graph: ResearchQuestionGraph,
    review: ScientificReview,
    retrieval: CapabilityRetrievalResult,
    *,
    capability_registry: CapabilityRegistry | None = None,
    runtime_registry: EvidenceRuntimeRegistry | None = None,
) -> tuple[EvidenceEntryEligibleLane, ...]:
    """Return exact approved Search-to-Citation lanes in graph order.

    The approved frozen node is authoritative.  Current retrieval and both
    Registries are additional checks and may only remove eligibility.
    """

    capabilities = capability_registry or CapabilityRegistry()
    runtimes = runtime_registry or EvidenceRuntimeRegistry(capabilities)
    _validate_source_identities(graph, review, retrieval, capabilities)
    if (
        review.status is not ScientificReviewStatus.APPROVED
        or not review.can_proceed_to_capability_retrieval
    ):
        return ()

    descriptors = {(item.capability_id, item.version): item for item in capabilities.capabilities()}
    search_registration = runtimes.by_capability(*PUBMED_SEARCH_CAPABILITY)
    citation_registration = runtimes.by_capability(*PUBMED_CITATION_CAPABILITY)
    search_descriptor = descriptors[PUBMED_SEARCH_CAPABILITY]
    citation_descriptor = descriptors[PUBMED_CITATION_CAPABILITY]
    declared_constraints = normalize_execution_constraints(graph.intent.constraints)
    matches = {item.node_id: item for item in retrieval.node_matches}
    if len(matches) != len(retrieval.node_matches):
        raise EvidenceEntryEligibilityError(
            "Capability retrieval contains duplicate question-node matches"
        )

    eligible: list[EvidenceEntryEligibleLane] = []
    for node in graph.nodes:
        node_snapshot = asdict(node)
        match = matches.get(node.node_id)
        if match is None:
            continue
        candidate_keys = {(item.capability_id, item.version) for item in match.candidates}
        if not {
            PUBMED_SEARCH_CAPABILITY,
            PUBMED_CITATION_CAPABILITY,
        }.issubset(candidate_keys):
            continue
        if not question_node_authorizes_evidence_lane(
            node_snapshot,
            capability_id=search_descriptor.capability_id,
            capability_version=search_descriptor.version,
            capability_class=search_descriptor.capability_class,
        ):
            continue
        if not question_node_authorizes_evidence_lane(
            node_snapshot,
            capability_id=citation_descriptor.capability_id,
            capability_version=citation_descriptor.version,
            capability_class=citation_descriptor.capability_class,
        ):
            continue
        if _blocked_constraints(search_descriptor, declared_constraints) or (
            _blocked_constraints(citation_descriptor, declared_constraints)
        ):
            continue
        eligible.append(
            EvidenceEntryEligibleLane(
                node_id=node.node_id,
                node_snapshot=node_snapshot,
                node_sha256=_canonical_sha256(node_snapshot),
                ordered_operations=(
                    EvidenceOperationKind.PUBMED_SEARCH,
                    EvidenceOperationKind.PUBMED_CITATION_VERIFICATION,
                ),
                search_registration=search_registration,
                citation_registration=citation_registration,
                declared_execution_constraints=declared_constraints,
            )
        )
    return tuple(eligible)


def build_evidence_entry_candidate(
    *,
    task_id: str,
    control_session_id: str,
    action_key_sha256: str,
    model_executor_identity_sha256: str,
    source_bundle: TaskDecompositionBundle,
    graph: ResearchQuestionGraph,
    review: ScientificReview,
    retrieval: CapabilityRetrievalResult,
    eligible_lane: EvidenceEntryEligibleLane,
    query: str,
    retmax: int,
    sort: str,
    query_rationale: str,
    entity_query_clause: str,
    included_concepts: tuple[str, ...],
    explicit_exclusions: tuple[str, ...],
    unresolved_context_handling: str,
    host_model_action_source_binding: dict[str, Any],
    capability_registry: CapabilityRegistry | None = None,
    runtime_registry: EvidenceRuntimeRegistry | None = None,
) -> EvidenceEntryCandidate:
    """Build one content-derived, non-executable Evidence entry candidate."""

    capabilities = capability_registry or CapabilityRegistry()
    runtimes = runtime_registry or EvidenceRuntimeRegistry(capabilities)
    lanes = evidence_entry_runtime_eligible_lanes(
        graph,
        review,
        retrieval,
        capability_registry=capabilities,
        runtime_registry=runtimes,
    )
    current_lane = next(
        (item for item in lanes if item.node_id == eligible_lane.node_id),
        None,
    )
    if current_lane != eligible_lane:
        raise EvidenceEntryCandidateError(
            "Selected Evidence lane is absent from current exact eligibility"
        )
    _validate_candidate_source_bundle(source_bundle, task_id, graph, review)
    _validate_sha256(action_key_sha256, "action_key_sha256")
    _validate_sha256(
        model_executor_identity_sha256,
        "model_executor_identity_sha256",
    )
    source_binding = dict(host_model_action_source_binding)
    if (
        source_binding.get("task_id") != task_id
        or source_binding.get("action_type") != "AUTHOR_EVIDENCE_ENTRY"
        or source_binding.get("expected_action_key_sha256") != action_key_sha256
    ):
        raise EvidenceEntryCandidateError(
            "Host source binding does not match the Evidence-entry action"
        )

    normalized_query = _normalized_text(query, "query")
    if len(normalized_query) > _MAX_QUERY_LENGTH:
        raise EvidenceEntryCandidateError("PubMed query exceeds the entry length limit")
    if _UNSAFE_QUERY_PATTERN.search(normalized_query):
        raise EvidenceEntryCandidateError("PubMed query contains a credential marker or local path")
    normalized_clause = _normalized_text(entity_query_clause, "entity_query_clause")
    if normalized_clause not in normalized_query:
        raise EvidenceEntryCandidateError(
            "entity_query_clause must be an exact component of the normalized query"
        )
    rationale = _normalized_text(query_rationale, "query_rationale")
    unresolved_handling = _normalized_text(
        unresolved_context_handling,
        "unresolved_context_handling",
    )
    concepts = _normalized_string_tuple(
        included_concepts,
        "included_concepts",
        required=True,
    )
    exclusions = _normalized_string_tuple(
        explicit_exclusions,
        "explicit_exclusions",
        required=False,
    )
    try:
        request = QuestionBoundPubMedSearchRequest(
            query=normalized_query,
            source_decomposition_bundle_id=(source_bundle.decomposition_bundle_id),
            research_question_graph_id=graph.graph_id,
            research_question_node_id=current_lane.node_id,
            retmax=retmax,
            sort=sort,
        )
    except ValueError as error:
        raise EvidenceEntryCandidateError("Question-bound PubMed request is invalid") from error
    execution_request = pubmed_search_execution_request(
        task_id=task_id,
        request=request,
    )
    execution_request_sha256 = _canonical_sha256(execution_request)
    descriptor_map = {
        (item.capability_id, item.version): item for item in capabilities.capabilities()
    }
    search_descriptor = descriptor_map[PUBMED_SEARCH_CAPABILITY]
    citation_descriptor = descriptor_map[PUBMED_CITATION_CAPABILITY]
    unresolved_snapshot = _json_compatible(
        {
            field: value
            for field, value in asdict(graph.intent.context).items()
            if value.get("status") == "UNRESOLVED"
        }
    )
    omissions = {
        "unselected_node_ids": [
            node.node_id for node in graph.nodes if node.node_id != current_lane.node_id
        ],
        "unselected_candidate_capability_classes": sorted(
            {
                capability_class
                for node in graph.nodes
                for capability_class in node.candidate_capability_classes
                if node.node_id != current_lane.node_id
                or capability_class not in {"evidence_search", "citation_verification"}
            }
        ),
        "unmatched_capability_classes": sorted(
            {
                capability_class
                for match in retrieval.node_matches
                for capability_class in match.unmatched_classes
            }
        ),
        "selected_node_dependencies": list(current_lane.node_snapshot.get("dependencies", ())),
        "declared_execution_constraints": list(current_lane.declared_execution_constraints),
        "downstream_evidence_stages_not_authorized": [
            "RELEVANCE_SCREENING",
            "FULL_TEXT_REVIEW",
            "EVIDENCE_SYNTHESIS",
            "CLAIM_LEDGER",
            "RESEARCH_REPORT",
        ],
    }
    request_snapshot = asdict(request)
    identity: dict[str, Any] = {
        "schema_version": "0.1.0",
        "candidate_id": "",
        "task_id": task_id,
        "control_session_id": control_session_id,
        "action_key_sha256": action_key_sha256,
        "model_executor_identity_sha256": model_executor_identity_sha256,
        "source_decomposition_bundle_id": source_bundle.decomposition_bundle_id,
        "source_decomposition_bundle_artifact": dict(source_bundle.artifact_index_artifact),
        "source_intent_id": graph.intent.intent_id,
        "research_question_graph_id": graph.graph_id,
        "scientific_review_id": review.review_id,
        "capability_retrieval_id": retrieval.retrieval_id,
        "capability_retrieval_sha256": _canonical_sha256(retrieval.to_dict()),
        "capability_registry_sha256": capabilities.registry_sha256,
        "selection_policy_registry_sha256": (capabilities.selection_policy_registry_sha256),
        "playbook_registry_sha256": capabilities.playbook_registry_sha256,
        "evidence_runtime_registry_sha256": runtimes.registry_sha256,
        "selected_question_node": _json_compatible(current_lane.node_snapshot),
        "selected_question_node_sha256": current_lane.node_sha256,
        "search_registration": _registration_snapshot(current_lane.search_registration),
        "citation_registration": _registration_snapshot(current_lane.citation_registration),
        "search_descriptor_snapshot": capability_descriptor_snapshot(search_descriptor),
        "search_descriptor_sha256": capability_descriptor_sha256(search_descriptor),
        "citation_descriptor_snapshot": capability_descriptor_snapshot(citation_descriptor),
        "citation_descriptor_sha256": capability_descriptor_sha256(citation_descriptor),
        "ordered_lane": [item.value for item in current_lane.ordered_operations],
        "query": normalized_query,
        "retmax": request.retmax,
        "sort": request.sort,
        "query_rationale": rationale,
        "entity_query_clause": normalized_clause,
        "included_concepts": list(concepts),
        "explicit_exclusions": list(exclusions),
        "unresolved_context_snapshot": unresolved_snapshot,
        "unresolved_context_handling": unresolved_handling,
        "visible_omissions": omissions,
        "declared_execution_constraints": list(current_lane.declared_execution_constraints),
        "full_scope_claim": False,
        "network_execution_authorized": False,
        "host_model_action_source_binding": source_binding,
        "question_bound_pubmed_search_request": request_snapshot,
        "pubmed_search_execution_request": execution_request,
        "execution_request_sha256": execution_request_sha256,
        "candidate_sha256": "",
    }
    full_sha256 = _candidate_identity_sha256(identity)
    identity["candidate_id"] = f"evidence_entry_candidate_{full_sha256[:16]}"
    identity["candidate_sha256"] = full_sha256
    candidate = EvidenceEntryCandidate(
        **{
            **identity,
            "ordered_lane": tuple(identity["ordered_lane"]),
            "included_concepts": tuple(identity["included_concepts"]),
            "explicit_exclusions": tuple(identity["explicit_exclusions"]),
            "declared_execution_constraints": tuple(identity["declared_execution_constraints"]),
        }
    )
    validate_evidence_entry_candidate_identity(candidate)
    return candidate


def validate_evidence_entry_candidate_identity(
    candidate: EvidenceEntryCandidate,
) -> None:
    """Recompute all internal candidate identities without trusting its flags."""

    payload = candidate.to_dict()
    expected_sha256 = _candidate_identity_sha256(payload)
    if candidate.candidate_sha256 != expected_sha256 or candidate.candidate_id != (
        f"evidence_entry_candidate_{expected_sha256[:16]}"
    ):
        raise EvidenceEntryCandidateError("Evidence-entry candidate identity drifted")
    if candidate.full_scope_claim or candidate.network_execution_authorized:
        raise EvidenceEntryCandidateError(
            "Evidence-entry candidate cannot claim full scope or network authorization"
        )
    if candidate.selected_question_node_sha256 != _canonical_sha256(
        candidate.selected_question_node
    ):
        raise EvidenceEntryCandidateError("Selected question-node snapshot drifted")
    if candidate.execution_request_sha256 != _canonical_sha256(
        candidate.pubmed_search_execution_request
    ):
        raise EvidenceEntryCandidateError("PubMed execution-request identity drifted")
    try:
        request = QuestionBoundPubMedSearchRequest(**candidate.question_bound_pubmed_search_request)
    except (TypeError, ValueError) as error:
        raise EvidenceEntryCandidateError("Question-bound PubMed request is invalid") from error
    if pubmed_search_execution_request(task_id=candidate.task_id, request=request) != (
        candidate.pubmed_search_execution_request
    ):
        raise EvidenceEntryCandidateError("Question-bound and canonical PubMed requests disagree")


def evidence_entry_candidate_from_dict(
    payload: dict[str, Any],
) -> EvidenceEntryCandidate:
    """Restore and verify one persisted candidate."""

    try:
        candidate = EvidenceEntryCandidate(
            **{
                **payload,
                "ordered_lane": tuple(payload["ordered_lane"]),
                "included_concepts": tuple(payload["included_concepts"]),
                "explicit_exclusions": tuple(payload["explicit_exclusions"]),
                "declared_execution_constraints": tuple(payload["declared_execution_constraints"]),
            }
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceEntryCandidateError(
            "Persisted Evidence-entry candidate is malformed"
        ) from error
    if set(payload) != set(candidate.to_dict()):
        raise EvidenceEntryCandidateError("Persisted Evidence-entry candidate fields changed")
    validate_evidence_entry_candidate_identity(candidate)
    return candidate


def build_evidence_entry_scientific_review(
    *,
    candidate: EvidenceEntryCandidate,
    payload: dict[str, Any],
    reviewer_session_id: str,
    reviewer_model_executor_identity_sha256: str,
) -> EvidenceEntryScientificReview:
    """Parse one dedicated review without treating it as claim appraisal."""

    validate_evidence_entry_candidate_identity(candidate)
    _validate_sha256(
        reviewer_model_executor_identity_sha256,
        "reviewer_model_executor_identity_sha256",
    )
    recommendation = _normalized_text(
        str(payload.get("overall_recommendation", "")),
        "overall_recommendation",
    )
    if recommendation not in {"APPROVE", "REVISION_REQUIRED", "BLOCK"}:
        raise EvidenceEntryReviewError("Invalid Evidence-entry review recommendation")
    raw_dimensions = payload.get("dimension_results")
    if not isinstance(raw_dimensions, list):
        raise EvidenceEntryReviewError("dimension_results must be a list")
    dimensions: list[EvidenceEntryReviewDimension] = []
    seen: set[str] = set()
    for item in raw_dimensions:
        if not isinstance(item, dict):
            raise EvidenceEntryReviewError("Each review dimension must be an object")
        dimension = _normalized_text(str(item.get("dimension", "")), "dimension")
        if dimension not in EVIDENCE_ENTRY_REVIEW_DIMENSIONS or dimension in seen:
            raise EvidenceEntryReviewError(
                "Evidence-entry review has an unknown or duplicate dimension"
            )
        seen.add(dimension)
        try:
            verdict = EvidenceEntryReviewVerdict(str(item.get("verdict", "")))
        except ValueError as error:
            raise EvidenceEntryReviewError("Invalid Evidence-entry review verdict") from error
        dimensions.append(
            EvidenceEntryReviewDimension(
                dimension=dimension,
                verdict=verdict,
                rationale=_normalized_text(
                    str(item.get("rationale", "")),
                    f"{dimension}.rationale",
                ),
            )
        )
    if seen != set(EVIDENCE_ENTRY_REVIEW_DIMENSIONS):
        raise EvidenceEntryReviewError("Evidence-entry review dimensions are incomplete")
    critical_issues = _review_text_array(payload, "critical_issues")
    warnings = _review_text_array(payload, "warnings")
    revision_instructions = _review_text_array(
        payload,
        "revision_instructions",
    )
    has_fail = any(item.verdict is EvidenceEntryReviewVerdict.FAIL for item in dimensions)
    if recommendation == "APPROVE":
        if has_fail or critical_issues or revision_instructions:
            raise EvidenceEntryReviewError(
                "APPROVE conflicts with a FAIL, critical issue, or revision instruction"
            )
        status = EvidenceEntryReviewStatus.APPROVED
    elif recommendation == "BLOCK":
        status = EvidenceEntryReviewStatus.BLOCKED
    else:
        status = EvidenceEntryReviewStatus.REVISION_REQUIRED
    independence = (
        EvidenceEntryReviewIndependence.SAME_SESSION_NOT_INDEPENDENT
        if reviewer_session_id == candidate.control_session_id
        else (
            EvidenceEntryReviewIndependence.SEPARATE_CALL_SELF_ASSERTED
            if reviewer_model_executor_identity_sha256 == candidate.model_executor_identity_sha256
            else EvidenceEntryReviewIndependence.DISTINCT_EXECUTOR_SELF_ASSERTED
        )
    )
    review_identity: dict[str, Any] = {
        "schema_version": "0.1.0",
        "review_id": "",
        "candidate_id": candidate.candidate_id,
        "candidate_sha256": candidate.candidate_sha256,
        "status": status.value,
        "dimension_results": [asdict(item) for item in dimensions],
        "critical_issues": list(critical_issues),
        "warnings": list(warnings),
        "revision_instructions": list(revision_instructions),
        "summary": _normalized_text(str(payload.get("summary", "")), "summary"),
        "reviewer_session_id": _normalized_text(
            reviewer_session_id,
            "reviewer_session_id",
        ),
        "reviewer_model_executor_identity_sha256": (reviewer_model_executor_identity_sha256),
        "independence": independence.value,
        "can_enter_researcher_decision": (status is EvidenceEntryReviewStatus.APPROVED),
        "review_sha256": "",
    }
    review_sha256 = _review_identity_sha256(review_identity)
    review_identity["review_id"] = f"evidence_entry_review_{review_sha256[:16]}"
    review_identity["review_sha256"] = review_sha256
    review = EvidenceEntryScientificReview(
        **{
            **review_identity,
            "status": status,
            "dimension_results": tuple(dimensions),
            "critical_issues": critical_issues,
            "warnings": warnings,
            "revision_instructions": revision_instructions,
            "independence": independence,
        }
    )
    validate_evidence_entry_scientific_review_identity(review, candidate=candidate)
    return review


def validate_evidence_entry_scientific_review_identity(
    review: EvidenceEntryScientificReview,
    *,
    candidate: EvidenceEntryCandidate,
) -> None:
    """Verify review content identity and exact candidate binding."""

    validate_evidence_entry_candidate_identity(candidate)
    if (
        review.candidate_id != candidate.candidate_id
        or review.candidate_sha256 != candidate.candidate_sha256
    ):
        raise EvidenceEntryReviewError("Evidence-entry review changed candidate")
    payload = review.to_dict()
    expected_sha256 = _review_identity_sha256(payload)
    if review.review_sha256 != expected_sha256 or review.review_id != (
        f"evidence_entry_review_{expected_sha256[:16]}"
    ):
        raise EvidenceEntryReviewError("Evidence-entry review identity drifted")
    dimensions = tuple(item.dimension for item in review.dimension_results)
    if len(set(dimensions)) != len(dimensions) or set(dimensions) != set(
        EVIDENCE_ENTRY_REVIEW_DIMENSIONS
    ):
        raise EvidenceEntryReviewError("Evidence-entry review dimensions are incomplete")
    has_fail = any(
        item.verdict is EvidenceEntryReviewVerdict.FAIL for item in review.dimension_results
    )
    if review.status is EvidenceEntryReviewStatus.APPROVED:
        if (
            has_fail
            or review.critical_issues
            or review.revision_instructions
            or not review.can_enter_researcher_decision
        ):
            raise EvidenceEntryReviewError("Approved Evidence-entry review is inconsistent")
    elif review.can_enter_researcher_decision:
        raise EvidenceEntryReviewError(
            "Non-approved Evidence-entry review cannot enter researcher decision"
        )


def evidence_entry_scientific_review_from_dict(
    payload: dict[str, Any],
    *,
    candidate: EvidenceEntryCandidate,
) -> EvidenceEntryScientificReview:
    """Restore and verify one persisted dedicated review."""

    try:
        dimensions = tuple(
            EvidenceEntryReviewDimension(
                dimension=str(item["dimension"]),
                verdict=EvidenceEntryReviewVerdict(str(item["verdict"])),
                rationale=str(item["rationale"]),
            )
            for item in payload["dimension_results"]
        )
        review = EvidenceEntryScientificReview(
            **{
                **payload,
                "status": EvidenceEntryReviewStatus(str(payload["status"])),
                "dimension_results": dimensions,
                "critical_issues": tuple(payload["critical_issues"]),
                "warnings": tuple(payload["warnings"]),
                "revision_instructions": tuple(payload["revision_instructions"]),
                "independence": EvidenceEntryReviewIndependence(str(payload["independence"])),
            }
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceEntryReviewError("Persisted Evidence-entry review is malformed") from error
    if set(payload) != set(review.to_dict()):
        raise EvidenceEntryReviewError("Persisted Evidence-entry review fields changed")
    validate_evidence_entry_scientific_review_identity(review, candidate=candidate)
    return review


def _validate_source_identities(
    graph: ResearchQuestionGraph,
    review: ScientificReview,
    retrieval: CapabilityRetrievalResult,
    registry: CapabilityRegistry,
) -> None:
    if review.graph_id != graph.graph_id:
        raise EvidenceEntryEligibilityError(
            "Scientific review does not belong to the question graph"
        )
    if retrieval.graph_id != graph.graph_id or retrieval.review_id != review.review_id:
        raise EvidenceEntryEligibilityError(
            "Capability retrieval does not belong to the approved graph and review"
        )
    if retrieval.registry_version != registry.registry_version:
        raise EvidenceEntryEligibilityError("Capability Registry version drifted")
    if retrieval.selection_policy_registry_sha256 != registry.selection_policy_registry_sha256:
        raise EvidenceEntryEligibilityError("Capability selection-policy Registry drifted")


def _validate_candidate_source_bundle(
    bundle: TaskDecompositionBundle,
    task_id: str,
    graph: ResearchQuestionGraph,
    review: ScientificReview,
) -> None:
    if bundle.task_id != task_id:
        raise EvidenceEntryCandidateError("Decomposition bundle belongs to another task")
    if _canonical_sha256(bundle.question_graph) != _canonical_sha256(graph.to_dict()):
        raise EvidenceEntryCandidateError(
            "Question graph differs from the immutable decomposition bundle"
        )
    if _canonical_sha256(bundle.scientific_review) != _canonical_sha256(review.to_dict()):
        raise EvidenceEntryCandidateError(
            "Scientific review differs from the immutable decomposition bundle"
        )
    if bundle.intent.get("intent_id") != graph.intent.intent_id:
        raise EvidenceEntryCandidateError(
            "ResearchIntent differs from the immutable decomposition bundle"
        )


def _registration_snapshot(
    registration: EvidenceRuntimeRegistration,
) -> dict[str, Any]:
    value = asdict(registration)
    value["operation_kind"] = registration.operation_kind.value
    value["predecessor_operation_kind"] = (
        registration.predecessor_operation_kind.value
        if registration.predecessor_operation_kind is not None
        else None
    )
    return value


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, StrEnum):
        return value.value
    return value


def _candidate_identity_sha256(payload: dict[str, Any]) -> str:
    identity = dict(payload)
    identity["candidate_id"] = ""
    identity["candidate_sha256"] = ""
    return _canonical_sha256(identity)


def _review_identity_sha256(payload: dict[str, Any]) -> str:
    identity = dict(payload)
    identity["review_id"] = ""
    identity["review_sha256"] = ""
    return _canonical_sha256(identity)


def _normalized_text(value: str, label: str) -> str:
    normalized = " ".join(value.split())
    if not normalized:
        error_type = (
            EvidenceEntryReviewError
            if label
            in {
                "overall_recommendation",
                "dimension",
                "summary",
                "reviewer_session_id",
            }
            or label.endswith(".rationale")
            else EvidenceEntryCandidateError
        )
        raise error_type(f"{label} must not be empty")
    return normalized


def _normalized_string_tuple(
    values: tuple[Any, ...],
    label: str,
    *,
    required: bool,
) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise EvidenceEntryCandidateError(f"{label} must be a sequence")
    normalized: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            error_type = (
                EvidenceEntryReviewError
                if label in {"critical_issues", "warnings", "revision_instructions"}
                else EvidenceEntryCandidateError
            )
            raise error_type(f"{label} contains an invalid item")
        normalized.append(" ".join(value.split()))
    if required and not normalized:
        raise EvidenceEntryCandidateError(f"{label} must not be empty")
    if len(set(normalized)) != len(normalized):
        error_type = (
            EvidenceEntryReviewError
            if label in {"critical_issues", "warnings", "revision_instructions"}
            else EvidenceEntryCandidateError
        )
        raise error_type(f"{label} contains duplicates")
    return tuple(normalized)


def _review_text_array(
    payload: dict[str, Any],
    label: str,
) -> tuple[str, ...]:
    values = payload.get(label)
    if not isinstance(values, list):
        raise EvidenceEntryReviewError(f"{label} must be a list")
    return _normalized_string_tuple(
        tuple(values),
        label,
        required=False,
    )


def _validate_sha256(value: str, label: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise EvidenceEntryCandidateError(f"{label} must be a lowercase SHA-256")


def _blocked_constraints(descriptor: Any, constraints: tuple[str, ...]) -> tuple[str, ...]:
    scope = capability_execution_scope(
        capability_class=descriptor.capability_class,
        network_required=descriptor.network_required,
        resource_ids=descriptor.resource_ids,
    )
    return blocking_execution_constraints(
        constraints,
        is_data_analysis=scope.is_data_analysis,
        requires_download=scope.requires_data_download,
        uses_registered_dataset=scope.uses_registered_dataset,
    )


def _canonical_sha256(payload: object) -> str:
    if not isinstance(payload, dict):
        raise EvidenceEntryCandidateError("Evidence-entry identity payload must be an object")
    serialized = canonical_json_bytes(
        payload,
        error_type=EvidenceEntryCandidateError,
        error_message="Evidence-entry identity payload is not canonical JSON",
    )
    return hashlib.sha256(serialized).hexdigest()
