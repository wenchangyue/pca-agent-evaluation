"""Synthetic D-249 content checks, not independent scientific approval."""

from copy import deepcopy

import pytest
from jsonschema import ValidationError

from pca_research_agent.planning.task_literature_scope import draft_literature_scope
from pca_research_agent.review.literature_scope import (
    DIMENSIONS,
    literature_scope_review_request,
    validate_literature_scope_review,
)
from tests.unit.test_task_boundary_confirmation import setup


@pytest.fixture
def case(tmp_path):
    _, packet, _ = setup(tmp_path)
    graph = packet["front_door"]["research_question_graph"]
    scope = draft_literature_scope(graph, explicit_screening=True, qualitative=True)
    boundary = packet["front_door"]["task_boundary"]
    request = literature_scope_review_request(graph, scope, task_boundary=boundary)
    candidate = {"target_sha256": request["target_sha256"],
        "recommendation": "APPROVE_SCOPED_LITERATURE",
        "node_reviews": {node: {d: {"status": "PASS", "rationale": "Synthetic scoped check."}
                                for d in DIMENSIONS} for node in scope["included_literature_nodes"]},
        "full_question_concerns": ["Experimental validation remains unavailable."]}
    return graph, scope, candidate, boundary


def test_scope_verdict_never_approves_full_graph_or_grants_execution(case):
    graph, scope, candidate, boundary = case
    before = deepcopy((graph, scope, candidate))
    result = validate_literature_scope_review(graph, scope, candidate, task_boundary=boundary)
    assert result["status"] == "APPROVE_SCOPED_LITERATURE"
    assert result["original_dependency_obligations"] == scope["original_dependency_obligations"]
    assert result["original_question_scope"] == scope["original_question_scope"]
    assert not any(result[key] for key in ("full_question_approved", "original_question_completed",
                                          "execution_authorized", "report_authorized"))
    assert result["independent_receipt_required"] and result["confirmed_boundary_required"]
    assert (graph, scope, candidate) == before


@pytest.mark.parametrize("mutation", ["hash", "omitted_node", "omitted_dimension", "false_approval",
                                    "blank_reason", "extra_authority", "old_approval", "scope_tamper"])
def test_incomplete_or_misbound_scope_review_rejected(case, mutation):
    graph, scope, candidate, boundary = case
    node = next(iter(candidate["node_reviews"]))
    if mutation == "hash":
        candidate["target_sha256"] = "0" * 64
    elif mutation == "omitted_node":
        del candidate["node_reviews"][node]
    elif mutation == "omitted_dimension":
        del candidate["node_reviews"][node][DIMENSIONS[0]]
    elif mutation == "false_approval":
        candidate["node_reviews"][node][DIMENSIONS[0]]["status"] = "REVISE"
    elif mutation == "blank_reason":
        candidate["node_reviews"][node][DIMENSIONS[0]]["rationale"] = " "
    elif mutation == "extra_authority":
        candidate["full_question_approved"] = True
    elif mutation == "old_approval":
        candidate["recommendation"] = "APPROVED"
    else:
        scope["original_dependency_obligations"] = []
    with pytest.raises((ValueError, ValidationError)):
        validate_literature_scope_review(graph, scope, candidate, task_boundary=boundary)


@pytest.mark.parametrize("status,verdict", [("REVISE", "REVISE_SCOPE"),
                                          ("NEEDS_CLARIFICATION", "NEEDS_CLARIFICATION")])
def test_literature_defect_still_blocks_even_when_full_graph_is_deferred(case, status, verdict):
    graph, scope, candidate, boundary = case
    node = next(iter(candidate["node_reviews"]))
    candidate["node_reviews"][node]["source_identity_and_context"]["status"] = status
    candidate["recommendation"] = verdict
    assert validate_literature_scope_review(graph, scope, candidate, task_boundary=boundary)["status"] == verdict


def test_changed_resource_boundary_cannot_reuse_review(case):
    graph, scope, candidate, boundary = case
    boundary["cost_ceiling_usd"] += 1
    with pytest.raises(ValidationError):
        validate_literature_scope_review(graph, scope, candidate, task_boundary=boundary)
