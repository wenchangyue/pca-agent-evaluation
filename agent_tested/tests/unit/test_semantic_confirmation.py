"""Versioned semantic boundary integration; synthetic model output only."""
from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.semantic_confirmation import recorded_semantic_draft
from pca_research_agent.coordinator.subscription_preparation import RecordedPreparationClient
from pca_research_agent.coordinator.task_boundary_confirmation import (
    packet_sha256,
    prepare_confirmation_packet,
    validate_confirmation_packet,
)
from pca_research_agent.decomposition.strict_preparation import prepare_strict_research
from tests.unit.test_preparation_scope import setup
from tests.unit.test_strict_preparation import TEXT
from tests.unit.test_subscription_preparation import symbols as reference_fixture

symbols = reference_fixture


def prepared_boundary(tmp_path, symbols, version="1.2.0"):
    caller, transport, scope = setup(tmp_path, symbols)
    client = RecordedPreparationClient(caller)
    prepare_strict_research(TEXT, intent_client=client, graph_client=client, symbols=symbols)
    draft = recorded_semantic_draft(runs_root=caller.root,
        preparation={"task_id": caller.task_id, "scope": scope}, symbols=symbols,
        cost_ceiling_usd=1, max_attempts=2)
    envelope = replace(caller.control.budget(caller.task_id).envelope, task_id="semantic-research",
                       stages=("scientific_review",), boundary_sha256=packet_sha256(draft["task_boundary"]))
    packet = prepare_confirmation_packet(draft, envelope, symbols=symbols,
                                         schema_version=version, runs_root=caller.root)
    return caller, transport, packet, envelope


def test_semantic_boundary_native_confirmation_and_restart(tmp_path, symbols):
    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore

    caller, transport, packet, envelope = prepared_boundary(tmp_path, symbols)
    caller.control.start_session(task_id=envelope.task_id, raw_request=TEXT)
    confirmed = caller.control.confirm_task_boundary(envelope.task_id, packet,
        expected_sha256=packet_sha256(packet), researcher_id="synthetic-operator", symbols=symbols)
    caller.control.bind_envelope(envelope.task_id, envelope)
    assert TaskBudgetControlStore(caller.root).confirmed_boundary(envelope.task_id) == confirmed
    assert confirmed["scientific_review_required"] and not confirmed["report_authorized"]
    assert len(transport.calls) == 2


@pytest.mark.parametrize("mutation", ["question", "receipt", "scope", "identity", "same_task"])
def test_semantic_packet_cannot_change_recorded_sources(tmp_path, symbols, mutation):
    caller, _, packet, _ = prepared_boundary(tmp_path, symbols)
    changed = deepcopy(packet)
    draft = changed["front_door"]
    if mutation == "question":
        draft["research_question_graph"]["nodes"][0]["question"] = "Changed question"
    elif mutation == "receipt":
        draft["preparation_receipts"]["research_intent_extraction"]["sha256"] = "f" * 64
    elif mutation == "scope":
        draft["preparation"]["scope"]["raw_text"] = "Changed input"
    elif mutation == "identity":
        draft["research_intent"]["subjects"][0]["normalized_name"] = "TP53"
    else:
        changed["task_id"] = caller.task_id
    with pytest.raises(ValueError):
        validate_confirmation_packet(changed, runs_root=caller.root)


def test_semantic_packet_requires_source_root(tmp_path, symbols):
    _, _, packet, _ = prepared_boundary(tmp_path, symbols)
    with pytest.raises(ValueError, match="runs root"):
        validate_confirmation_packet(packet)


def test_screening_question_cannot_be_changed_after_binding(tmp_path, symbols):
    caller, _, packet, _ = prepared_boundary(tmp_path, symbols, "1.5.0")
    packet["delivery_scope"]["screening_questions"][0]["question"] = "Prove a causal mechanism"
    with pytest.raises(ValueError, match="delivery scope differs"):
        validate_confirmation_packet(packet, runs_root=caller.root)


def test_initial_confirmation_rechecks_real_identity_reference(tmp_path, symbols):
    caller, _, packet, envelope = prepared_boundary(tmp_path, symbols)
    symbols.symbols = {}
    with pytest.raises(ValueError):
        prepare_confirmation_packet(packet["front_door"], envelope, symbols=symbols,
                                    schema_version="1.2.0", runs_root=caller.root)


@pytest.mark.parametrize("version", ["1.2.0", "1.3.0", "1.4.0", "1.5.0"])
def test_semantic_boundary_reaches_independent_review_and_plan(tmp_path, symbols, version):
    from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
    from pca_research_agent.coordinator.subscription_calls import SubscriptionScientificCaller
    from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
    from pca_research_agent.planning.focus import research_question_graph_from_payload
    from pca_research_agent.planning.task_literature_plan import build_task_literature_plan
    from tests.unit.test_scientific_review import _approve_payload
    from tests.unit.test_subscription_native import raw_result

    preparation, _, packet, envelope = prepared_boundary(tmp_path, symbols, version)
    control = preparation.control
    control.start_session(task_id=envelope.task_id, raw_request=TEXT)
    control.confirm_task_boundary(envelope.task_id, packet, expected_sha256=packet_sha256(packet),
                                  researcher_id="synthetic-operator", symbols=symbols)
    control.bind_envelope(envelope.task_id, envelope)
    graph = research_question_graph_from_payload(packet["front_door"]["research_question_graph"])
    class Reviewer:
        def execute(self, request):
            if version in {"1.3.0", "1.4.0", "1.5.0"}:
                assert request["prompt_version"] == ("scientific_review.v4" if version in {"1.4.0", "1.5.0"} else "scientific_review.v3")
                context = request["input_payload"]["confirmed_delivery_context"]
                assert context["confirmation_packet_sha256"] == packet_sha256(packet)
                assert context["delivery_scope"] == packet["delivery_scope"]
                assert not context["delivery_scope"]["full_scope_claim"]
                if version in {"1.4.0", "1.5.0"}:
                    assert context["recorded_confirmation"]["decision"] == "CONFIRM_TASK_BOUNDARY"
                    assert context["recorded_confirmation"]["researcher_id"] == "synthetic-operator"
                    policy = context["effective_admission_policy"]
                    assert policy["claim_level"] == "DESCRIPTIVE_SOURCE_CLASSIFICATION"
                    assert not policy["target_claim_asserted"] and not policy["original_dependency_waiver"]
                    assert not policy["final_report_release"]
            else:
                assert "confirmed_delivery_context" not in request["input_payload"]
            return raw_result(_approve_payload(graph))
    caller = SubscriptionScientificCaller(runs_root=preparation.root, task_id=envelope.task_id,
        config=preparation.config, client=Reviewer(), input_token_bound=lambda _: 1000,
        authorize_request=ConfirmedScientificScope(runs_root=preparation.root, task_id=envelope.task_id))
    review = review_confirmed_task_graph(caller)
    assert review["status"] == "APPROVED"
    plan = build_task_literature_plan(runs_root=preparation.root, task_id=envelope.task_id,
                                     decomposition_bundle_id=review["decomposition_bundle_id"])
    assert plan is not None
    if version == "1.5.0":
        from pca_research_agent.planning.store import ResearchPlanStore

        questions = packet["delivery_scope"]["screening_questions"]
        assert all(n.question == next(q["question"] for q in questions
                   if q["source_question_node_id"] == n.question_node_id) for n in plan.nodes)
        assert plan.coverage_budget.covered_question_node_count == 0
        store = ResearchPlanStore(preparation.root)
        store.persist(plan)
        assert store.load(task_id=plan.task_id, plan_id=plan.plan_id) == plan
        from pca_research_agent.coordinator.task_query_planning import (
            build_query_request,
            validate_query_request,
        )

        query_plan = build_task_literature_plan(
            runs_root=preparation.root, task_id=envelope.task_id,
            decomposition_bundle_id=review["decomposition_bundle_id"], schema_version="6.1.0",
        )
        store.persist(query_plan)
        request = build_query_request(runs_root=preparation.root, task_id=envelope.task_id,
                                      plan_id=query_plan.plan_id)
        assert request["external_data"]["screening_questions"] == questions
        originals = {q["question_node_id"]: q["question"]
                     for q in packet["delivery_scope"]["original_question_scope"]}
        assert all(q["question"] == originals[q["question_node_id"]]
                   for q in request["external_data"]["questions"])
        validate_query_request(runs_root=preparation.root, task_id=envelope.task_id, request=request)
        request["external_data"]["screening_questions"][0]["question"] = "Prove causality"
        with pytest.raises(ValueError, match="differs"):
            validate_query_request(runs_root=preparation.root, task_id=envelope.task_id, request=request)
    assert review_confirmed_task_graph(caller) == review


@pytest.mark.parametrize("change", ["omit", "scope", "packet_hash", "boundary"])
@pytest.mark.parametrize("version", ["1.3.0", "1.4.0"])
def test_scoped_review_rejects_context_substitution(tmp_path, symbols, change, version):
    from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
    from pca_research_agent.review.prompts import (
        confirmed_review_context,
        scientific_review_request_payload,
    )

    preparation, _, packet, envelope = prepared_boundary(tmp_path, symbols, version)
    control = preparation.control
    control.start_session(task_id=envelope.task_id, raw_request=TEXT)
    confirmation = control.confirm_task_boundary(envelope.task_id, packet,
        expected_sha256=packet_sha256(packet), researcher_id="synthetic", symbols=symbols)
    graph = packet["front_door"]["research_question_graph"]
    request = scientific_review_request_payload(graph, confirmed_delivery_context=confirmed_review_context(
        packet, confirmation=confirmation))
    if change == "omit":
        request = scientific_review_request_payload(graph)
    elif change == "scope":
        request["confirmed_delivery_context"]["delivery_scope"]["full_scope_claim"] = True
    elif change == "packet_hash":
        request["confirmed_delivery_context"]["confirmation_packet_sha256"] = "0" * 64
    else:
        request["confirmed_delivery_context"]["task_boundary"]["retrieval_limits"]["max_records"] = 999
    guard = ConfirmedScientificScope(runs_root=preparation.root, task_id=envelope.task_id)
    with pytest.raises(ValueError):
        guard(confirmation, "scientific_review", request)


def test_cli_replays_recorded_preparation_without_model_calls(tmp_path, symbols, capsys):
    import json
    from dataclasses import asdict

    from pca_research_agent.cli import main

    caller, transport, packet, envelope = prepared_boundary(tmp_path, symbols)
    reference = tmp_path / "preparation.json"
    reference.write_text(json.dumps(packet["front_door"]["preparation"]))
    model = tmp_path / "envelope.json"
    model.write_text(json.dumps(asdict(envelope)))
    assert main(["research", TEXT, "--recorded-preparation", str(reference),
        "--runs-root", str(caller.root), "--model-envelope-file", str(model),
        "--hgnc-snapshot", str(tmp_path / "synthetic_symbols.tsv"),
        "--hgnc-sha256", symbols.sha256, "--cost-ceiling-usd", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["confirmation_packet"] == packet and len(transport.calls) == 2


def test_cli_scoped_review_requires_explicit_subscription_semantic_input(capsys):
    from pca_research_agent.cli import main

    assert main(["research", TEXT, "--scoped-review"]) == 2
    assert "Scoped review needs" in capsys.readouterr().out


@pytest.mark.usefixtures("fixed_production_profile_clock")
def test_cli_scoped_review_prepares_exact_new_boundary(tmp_path, symbols, capsys):
    import json

    from pca_research_agent.cli import main

    caller, transport, packet, _ = prepared_boundary(tmp_path, symbols)
    reference = tmp_path / "preparation.json"
    reference.write_text(json.dumps(packet["front_door"]["preparation"]))
    assert main(["research", TEXT, "--recorded-preparation", str(reference),
        "--runs-root", str(caller.root), "--subscription-profile", "--scoped-review",
        "--hgnc-snapshot", str(tmp_path / "synthetic_symbols.tsv"),
        "--hgnc-sha256", symbols.sha256, "--cost-ceiling-usd", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    scoped = result["confirmation_packet"]
    assert scoped["schema_version"] == "1.4.0"
    assert scoped["front_door"] == packet["front_door"]
    assert scoped["delivery_scope"] == packet["delivery_scope"]
    assert len(transport.calls) == 2


@pytest.mark.parametrize("change", ["missing_confirmation", "identity", "claim_level", "waiver"])
def test_authority_aware_review_cannot_invent_authorization_or_relax_policy(tmp_path, symbols, change):
    from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
    from pca_research_agent.review.prompts import (
        confirmed_review_context,
        scientific_review_request_payload,
    )

    preparation, _, packet, envelope = prepared_boundary(tmp_path, symbols, "1.4.0")
    control = preparation.control
    control.start_session(task_id=envelope.task_id, raw_request=TEXT)
    confirmation = control.confirm_task_boundary(envelope.task_id, packet,
        expected_sha256=packet_sha256(packet), researcher_id="synthetic", symbols=symbols)
    if change == "missing_confirmation":
        with pytest.raises(ValueError, match="exact recorded confirmation"):
            confirmed_review_context(packet)
        return
    graph = packet["front_door"]["research_question_graph"]
    request = scientific_review_request_payload(graph,
        confirmed_delivery_context=confirmed_review_context(packet, confirmation=confirmation))
    context = request["confirmed_delivery_context"]
    if change == "identity":
        context["recorded_confirmation"]["researcher_id"] = "a different researcher"
    elif change == "claim_level":
        context["effective_admission_policy"]["claim_level"] = "CAUSAL"
    else:
        context["effective_admission_policy"]["original_dependency_waiver"] = True
    with pytest.raises(ValueError):
        ConfirmedScientificScope(runs_root=preparation.root, task_id=envelope.task_id)(
            confirmation, "scientific_review", request)
