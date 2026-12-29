"""Stable instructions and bounded payloads for focused-plan selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pca_research_agent.review.prompts import (
    SCIENTIFIC_REVIEW_DIMENSIONS,
    SCIENTIFIC_REVIEW_SYSTEM_RULES,
    scientific_review_request_payload,
)

FOCUSED_PLAN_SELECTION_SYSTEM_RULES = """
You propose one limited executable focus for a prostate-cancer research agent.
Do not answer the scientific question and do not claim that an analysis ran.
Select only exact node_id, capability_id, and version tuples listed in
applicable_capabilities. Never select rejected, unmatched, or absent capabilities.
Prefer the smallest scientifically useful executable slice aligned with the
researcher's actual question. Do not add nodes, capability classes, tools, datasets,
or versions. Do not describe a partial focus as the full research task.
Every focus_reason must explain why that exact runnable slice is useful now while
the omitted source nodes, classes, and dependencies remain explicitly unfinished.
Return only the declared structured object.
""".strip()

FOCUSED_PLAN_REVIEW_SYSTEM_RULES = (
    SCIENTIFIC_REVIEW_SYSTEM_RULES
    + "\n\n"
    + """
This is a second, independent review of a limited executable focus. You must
inspect focus_provenance as well as the focused ResearchQuestionGraph. Confirm
that the selected slice is scientifically useful and honestly bounded. Treat every
excluded source node, omitted capability class, and omitted dependency as unfinished
work. APPROVE must never imply that the full ResearchTask, full source graph, or any
omitted analysis is complete. Flag any selection that hides a load-bearing dependency,
misstates the allowed claim level, or would make the limited result misleading.
""".strip()
)

_FOCUSED_REVIEW_PROVENANCE_FIELDS = {
    "focused_plan_candidate_id",
    "source_decomposition_bundle_id",
    "source_graph_id",
    "source_review_id",
    "source_retrieval_id",
    "registry_version",
    "selection_policy_registry_sha256",
    "playbook_registry_sha256",
    "selections",
    "node_partitions",
    "class_gaps",
    "dependency_partitions",
    "coverage_budget",
    "full_scope_claim",
    "review_instruction",
}
_HOST_SOURCE_BINDING_FIELD = "host_model_action_source_binding"


def focused_plan_selection_request_payload(
    research_question_graph: Mapping[str, Any],
    scientific_review: Mapping[str, Any],
    capability_retrieval: Mapping[str, Any],
    runtime_eligible_selections: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the provider-neutral focused-selection request."""

    return {
        "system_rules": FOCUSED_PLAN_SELECTION_SYSTEM_RULES,
        "research_question_graph": dict(research_question_graph),
        "scientific_review": dict(scientific_review),
        "capability_retrieval": dict(capability_retrieval),
        "runtime_eligible_selections": [
            dict(item) for item in runtime_eligible_selections
        ],
        "output_contract": {
            "proposal_reason": (
                "why this limited executable focus is useful without claiming "
                "full-scope completion"
            ),
            "selections": [
                {
                    "node_id": "must match one source node_id",
                    "capability_id": (
                        "must match one applicable capability for that node"
                    ),
                    "version": "must match that exact applicable version",
                    "focus_reason": (
                        "why this exact slice should run while omissions remain "
                        "unfinished"
                    ),
                }
            ],
        },
    }


def focused_plan_selection_provider_input_payload(
    research_question_graph: Mapping[str, Any],
    scientific_review: Mapping[str, Any],
    capability_retrieval: Mapping[str, Any],
    runtime_eligible_selections: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the exact non-duplicative payload sent to the provider."""

    graph_nodes = research_question_graph.get("nodes")
    node_matches = capability_retrieval.get("node_matches")
    if (
        not isinstance(graph_nodes, Sequence)
        or isinstance(graph_nodes, (str, bytes))
        or not isinstance(node_matches, Sequence)
        or isinstance(node_matches, (str, bytes))
    ):
        raise TypeError("Focused selection sources must contain node arrays")
    eligible_keys: set[tuple[str, str, str]] = set()
    required_eligible_fields = {"node_id", "capability_id", "version"}
    for item in runtime_eligible_selections:
        if not isinstance(item, Mapping) or set(item) != required_eligible_fields:
            raise TypeError(
                "Every runtime-eligible selection must contain exactly node_id, "
                "capability_id, and version"
            )
        key = (
            str(item["node_id"]).strip(),
            str(item["capability_id"]).strip(),
            str(item["version"]).strip(),
        )
        if not all(key) or key in eligible_keys:
            raise TypeError(
                "Runtime-eligible selections must be unique and non-empty"
            )
        eligible_keys.add(key)
    match_by_node = {
        str(item.get("node_id")): item
        for item in node_matches
        if isinstance(item, Mapping)
    }
    retrieved_keys = {
        (
            str(match.get("node_id")),
            str(candidate.get("capability_id")),
            str(candidate.get("version")),
        )
        for match in node_matches
        if isinstance(match, Mapping)
        for candidate in match.get("candidates", [])
        if isinstance(candidate, Mapping)
    }
    if not eligible_keys.issubset(retrieved_keys):
        raise ValueError(
            "Runtime-eligible selection is absent from Capability retrieval"
        )
    source_nodes: list[dict[str, Any]] = []
    for node in graph_nodes:
        if not isinstance(node, Mapping):
            raise TypeError("Focused selection source node must be an object")
        node_id = str(node.get("node_id", ""))
        match = match_by_node.get(node_id, {})
        candidates = match.get("candidates", [])
        if not isinstance(candidates, Sequence) or isinstance(
            candidates,
            (str, bytes),
        ):
            raise TypeError("Focused selection candidates must be an array")
        applicable = [
            item
            for item in candidates
            if isinstance(item, Mapping)
            and (
                node_id,
                str(item.get("capability_id")),
                str(item.get("version")),
            )
            in eligible_keys
        ]
        applicable_classes = {
            str(item.get("capability_class")) for item in applicable
        }
        requested_classes = {
            str(item) for item in node.get("candidate_capability_classes", [])
        }
        unmatched_classes = sorted(
            {
                *(str(item) for item in match.get("unmatched_classes", [])),
                *(requested_classes - applicable_classes),
            }
        )
        runtime_status = (
            "READY"
            if requested_classes and not unmatched_classes
            else "PARTIAL"
            if applicable
            else "NO_EXECUTABLE_CAPABILITIES"
        )
        source_nodes.append(
            {
                "node_id": node_id,
                "question": node.get("question"),
                "priority": node.get("priority"),
                "dependencies": list(node.get("dependencies", [])),
                "candidate_capability_classes": list(
                    node.get("candidate_capability_classes", [])
                ),
                "allowed_claim_level": node.get("allowed_claim_level"),
                "applicable_capabilities": [
                    {
                        "capability_class": item.get("capability_class"),
                        "capability_id": item.get("capability_id"),
                        "version": item.get("version"),
                        "maturity": item.get("maturity"),
                        "requires_approval": item.get("requires_approval"),
                        "match_reason": item.get("match_reason"),
                    }
                    for item in applicable
                ],
                "unmatched_capability_classes": unmatched_classes,
                "runtime_selection_status": runtime_status,
            }
        )
    eligible_count = sum(
        len(item["applicable_capabilities"]) for item in source_nodes
    )
    unmatched_count = sum(
        len(item["unmatched_capability_classes"]) for item in source_nodes
    )
    runtime_selection_status = (
        "READY"
        if eligible_count and not unmatched_count
        else "PARTIAL"
        if eligible_count
        else "NO_EXECUTABLE_CAPABILITIES"
    )
    return {
        "research_intent": dict(research_question_graph.get("intent", {})),
        "source_graph_id": research_question_graph.get("graph_id"),
        "source_review": {
            "review_id": scientific_review.get("review_id"),
            "status": scientific_review.get("status"),
            "summary": scientific_review.get("summary"),
            "warnings": list(scientific_review.get("warnings", [])),
            "can_proceed_to_capability_retrieval": scientific_review.get(
                "can_proceed_to_capability_retrieval"
            ),
        },
        "capability_retrieval": {
            "retrieval_id": capability_retrieval.get("retrieval_id"),
            "registry_version": capability_retrieval.get("registry_version"),
            "selection_policy_registry_sha256": capability_retrieval.get(
                "selection_policy_registry_sha256"
            ),
            "status": capability_retrieval.get("status"),
            "runtime_selection_status": runtime_selection_status,
            "warnings": list(capability_retrieval.get("warnings", [])),
        },
        "source_nodes": source_nodes,
        "selection_constraints": {
            "minimum_selections": 1,
            "exact_applicable_capabilities_only": True,
            "one_implementation_per_node_and_class": True,
            "full_scope_claim": False,
            "omitted_scope_remains_uncompleted": True,
            "researcher_approval_required_for_experimental": True,
        },
    }


def focused_plan_review_request_payload(
    research_question_graph: Mapping[str, Any],
    focus_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the exact focused graph-plus-omission review request."""

    _validate_focused_review_provenance(focus_provenance)
    base = scientific_review_request_payload(research_question_graph)
    return {
        **base,
        "system_rules": FOCUSED_PLAN_REVIEW_SYSTEM_RULES,
        "focus_provenance": dict(focus_provenance),
    }


def focused_plan_review_provider_input_payload(
    research_question_graph: Mapping[str, Any],
    focus_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the non-duplicative payload for restricted focused review."""

    _validate_focused_review_provenance(focus_provenance)
    return {
        "research_question_graph": dict(research_question_graph),
        "required_dimensions": list(SCIENTIFIC_REVIEW_DIMENSIONS),
        "focus_provenance": dict(focus_provenance),
    }


def _validate_focused_review_provenance(
    focus_provenance: Mapping[str, Any],
) -> None:
    fields = set(focus_provenance)
    if fields not in {
        frozenset(_FOCUSED_REVIEW_PROVENANCE_FIELDS),
        frozenset((*_FOCUSED_REVIEW_PROVENANCE_FIELDS, _HOST_SOURCE_BINDING_FIELD)),
    }:
        raise TypeError("Focused review provenance fields are incomplete or unknown")
    if _HOST_SOURCE_BINDING_FIELD in focus_provenance:
        host_binding = focus_provenance[_HOST_SOURCE_BINDING_FIELD]
        if (
            not isinstance(host_binding, Mapping)
            or host_binding.get("source_type") != "CODEX_HOST_HANDOFF"
            or host_binding.get("action_type") != "FOCUS_SELECT"
        ):
            raise TypeError("Focused review Host source binding is invalid")
    string_fields = (
        "focused_plan_candidate_id",
        "source_decomposition_bundle_id",
        "source_graph_id",
        "source_review_id",
        "source_retrieval_id",
        "registry_version",
        "selection_policy_registry_sha256",
        "playbook_registry_sha256",
        "review_instruction",
    )
    if any(
        not isinstance(focus_provenance[field], str)
        or not focus_provenance[field].strip()
        for field in string_fields
    ):
        raise TypeError("Focused review provenance identities must be non-empty")
    for field in (
        "selections",
        "node_partitions",
        "class_gaps",
        "dependency_partitions",
    ):
        value = focus_provenance[field]
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise TypeError("Focused review provenance partitions must be arrays")
    if not focus_provenance["selections"] or not focus_provenance["node_partitions"]:
        raise ValueError("Focused review requires selections and complete node partitions")
    if not isinstance(focus_provenance["coverage_budget"], Mapping):
        raise TypeError("Focused review coverage budget must be an object")
    if focus_provenance["full_scope_claim"] is not False:
        raise ValueError("Focused review may not claim full ResearchTask scope")
