"""Synthetic graph-review responses bound to genuine native receipt machinery."""

import json
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.task_graph_review import (
    inspect_recorded_graph_review,
    review_confirmed_task_graph,
)
from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
from pca_research_agent.planning.focus import research_question_graph_from_payload
from pca_research_agent.review.service import ScientificReviewer
from tests.unit.test_budgeted_scientific_caller import TASK, harness
from tests.unit.test_scientific_review import _approve_payload


def prepared(tmp_path):
    caller, _, client = harness(tmp_path)
    graph = research_question_graph_from_payload(
        caller.control.confirmed_boundary(TASK)["packet"]["front_door"]["research_question_graph"],
    )
    client.response.output_text = json.dumps(_approve_payload(graph))
    caller.authorize_request = lambda *args: None  # Synthetic readiness, never production authority.
    return caller, client, graph


def test_confirmed_graph_review_binds_provider_provenance_and_resumes(tmp_path):
    caller, client, graph = prepared(tmp_path)
    result = review_confirmed_task_graph(caller)
    assert result["status"] == "APPROVED"
    bundle = TaskDecompositionBundleStore(caller.root).load(
        task_id=TASK, decomposition_bundle_id=result["decomposition_bundle_id"],
    )
    assert bundle.scientific_review_provider_call_receipt["call_id"] == result["provider_call_id"]
    assert bundle.question_graph["graph_id"] == graph.graph_id
    assert bundle.question_graph["source"] == "PLAYBOOK_FALLBACK"
    assert not result["report_authorized"]
    assert review_confirmed_task_graph(caller) == result and len(client.calls) == 1


def test_graph_review_cannot_substitute_the_confirmed_question(tmp_path):
    caller, client, graph = prepared(tmp_path)
    request = deepcopy(ScientificReviewer().build_model_request(graph))
    request["research_question_graph"]["nodes"][0]["question"] = "A different question"
    with pytest.raises(ValueError, match="exact confirmed"):
        caller.execute("scientific_review", request)
    assert not client.calls


def test_review_rejection_does_not_create_an_approved_bundle(tmp_path):
    caller, client, graph = prepared(tmp_path)
    payload = _approve_payload(graph)
    payload["overall_recommendation"] = "REVISE"
    payload["critical_issues"] = ["Synthetic scope mismatch."]
    payload["revision_instructions"] = ["Resolve the synthetic scope mismatch before execution."]
    client.response.output_text = json.dumps(payload)
    result = review_confirmed_task_graph(caller)
    assert result["status"] == "REVISE"
    assert result["decomposition_bundle_id"] is None
    assert not list(caller.root.rglob("task_decomposition_bundle_manifest.json"))
    assert len(client.calls) == 1


def test_invalid_revision_retains_receipt_and_blocks_without_new_call(tmp_path):
    caller, client, graph = prepared(tmp_path)
    payload = _approve_payload(graph)
    payload["overall_recommendation"] = "REVISE"
    payload["node_reviews"][0]["verdict"] = "REVISE"
    payload["node_reviews"][0]["revised_question"] = None
    client.response.output_text = json.dumps(payload)
    result = review_confirmed_task_graph(caller)
    assert result["status"] == "INVALID_SCIENTIFIC_REVIEW_OUTPUT"
    assert "requires revised_question" in result["validation_error"]
    assert result["provider_receipt_artifact"] and result["provider_call_id"]
    assert result["decomposition_bundle_id"] is None
    assert not result["automatic_retry"] and not result["research_task_completed"]
    assert not result["can_enter_claim_ledger"] and not result["report_authorized"]
    assert review_confirmed_task_graph(caller) == result and len(client.calls) == 1
    assert not list(caller.root.rglob("task_decomposition_bundle_manifest.json"))


@pytest.mark.parametrize("invalid", [False, True])
def test_inspection_is_read_only_and_preserves_invalid_verdict(tmp_path, invalid):
    caller, client, graph = prepared(tmp_path)
    assert inspect_recorded_graph_review(runs_root=caller.root, task_id=TASK)["status"] == "NO_RECORDED_REVIEW"
    assert not client.calls
    payload = _approve_payload(graph)
    if invalid:
        payload["node_reviews"][0]["verdict"] = "REVISE"
        payload["node_reviews"][0]["revised_question"] = None
    client.response.output_text = json.dumps(payload)
    recorded = review_confirmed_task_graph(caller)
    before = {p: p.read_bytes() for p in caller.root.rglob("*") if p.is_file()}
    result = inspect_recorded_graph_review(runs_root=caller.root, task_id=TASK)
    assert result["status"] == recorded["status"]
    assert result["scientific_verdict_valid"] is not invalid
    assert result["provider_receipt_artifact"] == recorded["provider_receipt_artifact"]
    assert result["read_only"] and not result["report_authorized"]
    assert not result["automatic_retry"] and not result["research_task_completed"]
    assert before == {p: p.read_bytes() for p in caller.root.rglob("*") if p.is_file()}
    assert len(client.calls) == 1


def test_subscription_inspection_and_cli_do_not_generate_calls(tmp_path, capsys):
    from pca_research_agent.cli import main
    from tests.unit.test_subscription_native import prepared as subscription_prepared

    caller, client = subscription_prepared(tmp_path)
    review_confirmed_task_graph(caller)
    before = {p: p.read_bytes() for p in caller.root.rglob("*") if p.is_file()}
    assert main(["inspect-question-review", "--task-id", caller.task_id,
                 "--runs-root", str(caller.root)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "APPROVED" and result["read_only"]
    assert len(client.calls) == 1
    assert before == {p: p.read_bytes() for p in caller.root.rglob("*") if p.is_file()}


def test_inspection_preserves_unsettled_receipt(tmp_path, monkeypatch):
    caller, client, _ = prepared(tmp_path)
    monkeypatch.setattr(caller.control, "settle_call",
                        lambda *args: (_ for _ in ()).throw(RuntimeError("synthetic interruption")))
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        review_confirmed_task_graph(caller)
    result = inspect_recorded_graph_review(runs_root=caller.root, task_id=TASK)
    assert result["status"] == "UNRESOLVED_REVIEW_CALL"
    assert caller.control.budget(TASK).pending is not None and len(client.calls) == 1
