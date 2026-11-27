"""Native synthetic D-249 subscription receipt; no live model or graph approval."""

from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.literature_scope_review import (
    confirmed_literature_review_request,
    load_confirmed_literature_review,
    review_confirmed_literature_scope,
)
from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
from pca_research_agent.coordinator.subscription_calls import SubscriptionScientificCaller
from pca_research_agent.coordinator.task_boundary_confirmation import (
    packet_sha256,
    prepare_confirmation_packet,
    validate_confirmation_packet,
)
from pca_research_agent.review.literature_scope import DIMENSIONS
from tests.unit.test_semantic_confirmation import prepared_boundary
from tests.unit.test_strict_preparation import TEXT
from tests.unit.test_subscription_native import raw_result
from tests.unit.test_subscription_preparation import symbols as reference_fixture

symbols = reference_fixture


def prepare(tmp_path, symbols):
    preparation, _, old, envelope = prepared_boundary(tmp_path, symbols, "1.6.0")
    envelope = replace(envelope, stages=("literature_scope_review",))
    packet = prepare_confirmation_packet(old["front_door"], envelope, symbols=symbols,
                                         schema_version="1.7.0", runs_root=preparation.root)
    control = preparation.control
    control.start_session(task_id=envelope.task_id, raw_request=TEXT)
    control.confirm_task_boundary(envelope.task_id, packet, expected_sha256=packet_sha256(packet),
                                  researcher_id="synthetic-operator", symbols=symbols)
    control.bind_envelope(envelope.task_id, envelope)
    return preparation, packet, envelope


def test_scoped_review_has_native_receipt_reuses_once_and_never_approves_full_graph(tmp_path, symbols, monkeypatch):
    preparation, packet, envelope = prepare(tmp_path, symbols)

    class Reviewer:
        calls = 0

        def execute(self, request):
            self.calls += 1
            value = request["input_payload"]
            assert value["confirmation_binding"]["packet_sha256"] == packet_sha256(packet)
            assert request["operation"] == "literature_scope_review"
            return raw_result({"target_sha256": value["target_sha256"],
                "recommendation": "APPROVE_SCOPED_LITERATURE",
                "node_reviews": {node: {key: {"status": "PASS", "rationale": "Synthetic check."}
                                        for key in DIMENSIONS}
                    for node in value["target"]["delivery_scope"]["included_literature_nodes"]},
                "full_question_concerns": ["Original scientific obligations remain unfulfilled."]})

    transport = Reviewer()
    guard = ConfirmedScientificScope(runs_root=preparation.root, task_id=envelope.task_id)
    caller = SubscriptionScientificCaller(runs_root=preparation.root, task_id=envelope.task_id,
        config=preparation.config, client=transport, input_token_bound=lambda _: 1000,
        authorize_request=guard)
    result = review_confirmed_literature_scope(caller)
    assert result["status"] == "APPROVE_SCOPED_LITERATURE"
    assert not result["full_question_approved"] and not result["execution_authorized"]
    assert result == review_confirmed_literature_scope(caller)
    assert result == load_confirmed_literature_review(runs_root=caller.root, task_id=caller.task_id,
                                                       call_id=result["provider_call_id"])
    assert transport.calls == 1
    rows = caller.control.model_calls(caller.task_id)
    assert len(rows) == 1 and rows[0]["settlement"]["outcome"] == "SUCCESS"
    assert caller.control.budget(caller.task_id).pending is None
    with pytest.raises(ValueError, match="reviewed decomposition"):
        guard.reviewed_bundle()
    with pytest.raises(ValueError, match="full-graph"):
        caller.execute("scientific_review", {})
    with pytest.raises(ValueError, match="settled"):
        load_confirmed_literature_review(runs_root=caller.root, task_id=caller.task_id, call_id="absent")

    from pca_research_agent.coordinator.scoped_literature_source import scoped_source_id
    from pca_research_agent.evidence.provenance import (
        compile_evidence_execution_provenance,
        verify_evidence_execution_provenance,
    )
    from pca_research_agent.planning.task_literature_plan import build_task_literature_plan

    source_id = scoped_source_id(result["provider_call_id"])
    guard.decomposition_bundle_id = source_id
    source = guard.reviewed_bundle()
    assert source.scientific_review["status"] == "APPROVE_SCOPED_LITERATURE"
    assert source.scientific_review["full_question_approved"] is False
    plan = build_task_literature_plan(runs_root=caller.root, task_id=caller.task_id,
                                      decomposition_bundle_id=source_id, schema_version="6.1.0")
    assert plan.can_execute and len(plan.nodes) == 4 * len(source.included_literature_nodes)
    assert plan.coverage_budget.covered_question_node_count == 0
    request = {"query": "SPOP prostate cancer", "retmax": 20}
    provenance = compile_evidence_execution_provenance(
        runs_root=caller.root, task_id=caller.task_id, source_decomposition_bundle_id=source_id,
        research_question_graph_id=source.question_graph["graph_id"],
        research_question_node_id=source.included_literature_nodes[0],
        capability_id="pca.evidence.pubmed_search", capability_version="0.2.0", execution_request=request)
    checks = verify_evidence_execution_provenance(provenance, runs_root=caller.root, task_id=caller.task_id,
        capability_id="pca.evidence.pubmed_search", capability_version="0.2.0",
        execution_request=request, upstream_manifest_artifact=None)
    assert "SCOPED_LITERATURE_SOURCE_VERIFIED" in checks
    assert "APPROVED_QUESTION_SOURCE_VERIFIED" not in checks

    import tests.unit.test_task_literature_executor as executor_fixture
    from pca_research_agent.coordinator.task_literature_executor import execute_task_literature_plan

    monkeypatch.setattr(executor_fixture, "reviewed", lambda _: (caller, guard, source, None, None))
    caller, network, plan, queries, sdk, fake = executor_fixture.prepared(tmp_path, all_bad=True)
    execution = execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert execution["status"] == "ALL_LITERATURE_LANES_ACCOUNTED"
    assert execution["coverage"]["executed_work_node_count"] == 2
    assert len(fake.calls) == 3 and not sdk.calls
    assert not execution["report_authorized"] and not execution["task_completion_authorized"]


@pytest.mark.parametrize("mutation", ["policy", "version", "stages", "confirmation_hash"])
def test_scope_boundary_cannot_be_silently_upgraded_or_rebound(tmp_path, symbols, mutation):
    preparation, packet, envelope = prepare(tmp_path, symbols)
    confirmation = deepcopy(preparation.control.confirmed_boundary(envelope.task_id))
    if mutation == "confirmation_hash":
        confirmation["packet_sha256"] = "0" * 64
        with pytest.raises(ValueError):
            confirmed_literature_review_request(confirmation, runs_root=preparation.root)
        return
    changed = deepcopy(packet)
    if mutation == "policy":
        changed["review_policy"]["full_question_approval_granted"] = True
    elif mutation == "version":
        changed["schema_version"] = "1.6.0"
    else:
        changed["model_envelope"]["stages"] = ["scientific_review"]
    with pytest.raises(ValueError):
        validate_confirmation_packet(changed, runs_root=preparation.root)
