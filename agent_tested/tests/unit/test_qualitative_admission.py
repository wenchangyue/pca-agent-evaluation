"""Synthetic new-policy end-to-end proof; no biomedical conclusion or network."""
import json
from copy import deepcopy
from dataclasses import replace

import pytest

import tests.unit.test_task_literature_executor as executor_fixture
from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
from pca_research_agent.coordinator.subscription_calls import SubscriptionScientificCaller
from pca_research_agent.coordinator.task_boundary_confirmation import (
    packet_sha256,
    prepare_confirmation_packet,
    validate_confirmation_packet,
)
from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
from pca_research_agent.coordinator.task_literature_executor import execute_task_literature_plan
from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.planning.focus import research_question_graph_from_payload
from pca_research_agent.providers.scientific_contracts import SCIENTIFIC_CONTRACTS
from pca_research_agent.reporting.abstract_admission_policy import (
    permits_qualitative,
    qualitative_policy,
)
from pca_research_agent.reporting.abstract_claim_admission import (
    _record_id,
    admit_abstract_direction_claims,
    validate_abstract_entry,
    verify_abstract_ledger_source,
)
from pca_research_agent.reporting.abstract_report_view import (
    build_abstract_report_view,
    render_verified_abstract_report,
)
from tests.unit.test_scientific_review import _approve_payload
from tests.unit.test_semantic_confirmation import prepared_boundary
from tests.unit.test_strict_preparation import TEXT
from tests.unit.test_subscription_native import raw_result
from tests.unit.test_subscription_preparation import symbols as reference_fixture

symbols = reference_fixture


def reviewed(tmp_path, symbols):
    preparation, _, packet, envelope = prepared_boundary(tmp_path, symbols, "1.6.0")
    envelope = replace(envelope, stages=("scientific_review", *SCIENTIFIC_CONTRACTS))
    packet = prepare_confirmation_packet(packet["front_door"], envelope, symbols=symbols,
                                          schema_version="1.6.0", runs_root=preparation.root)
    control = preparation.control
    control.start_session(task_id=envelope.task_id, raw_request=TEXT)
    control.confirm_task_boundary(envelope.task_id, packet, expected_sha256=packet_sha256(packet),
                                  researcher_id="synthetic-operator", symbols=symbols)
    control.bind_envelope(envelope.task_id, envelope)
    graph = research_question_graph_from_payload(packet["front_door"]["research_question_graph"])

    class Reviewer:
        def execute(self, request):
            assert request["input_payload"]["confirmed_delivery_context"]["effective_admission_policy"]["admission_policy"] == qualitative_policy()
            return raw_result(_approve_payload(graph))

    guard = ConfirmedScientificScope(runs_root=preparation.root, task_id=envelope.task_id)
    caller = SubscriptionScientificCaller(runs_root=preparation.root, task_id=envelope.task_id,
        config=replace(preparation.config, max_task_calls=24), client=Reviewer(),
        input_token_bound=lambda _: 1000, authorize_request=guard)
    result = review_confirmed_task_graph(caller)
    assert result["status"] == "APPROVED"
    bundle = TaskDecompositionBundleStore(caller.root).load(
        task_id=caller.task_id, decomposition_bundle_id=result["decomposition_bundle_id"])
    guard.decomposition_bundle_id = bundle.decomposition_bundle_id
    return caller, guard, bundle, None, graph


def test_qualitative_native_admission_retains_missing_quantities_and_source_checks(tmp_path, symbols, monkeypatch):
    from pca_research_agent.coordinator.abstract_report_review import review_abstract_report
    from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionWorkflow
    from tests.unit.test_abstract_report_provider_review import Reviewer

    monkeypatch.setattr(executor_fixture, "reviewed", lambda path: reviewed(path, symbols))
    caller, network, plan, queries, sdk, fake = executor_fixture.prepared(tmp_path)
    report_reviewer = Reviewer("APPROVE")

    class Transport:
        def __init__(self):
            self.calls = 0

        def execute(self, request):
            self.calls += 1
            source = report_reviewer if request["operation"] == "abstract_report_review" else sdk
            if source is report_reviewer:
                assert any("authorize no effect magnitude" in rule for rule in request["input_payload"]["system_rules"])
            response = source.create(text={"format": {"name": request["operation"] + "_candidate"}},
                                  input=[{"content": [{"text": json.dumps(request["input_payload"])}]}])
            payload = json.loads(response.output_text)
            if request["operation"] == "pubmed_relevance_blind_review":
                payload["schema_version"] = "1.0.0"  # Existing subscription host contract.
            return raw_result(payload, self.calls + 1)

    caller.client = Transport()
    execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    args = {"runs_root": caller.root, "task_id": caller.task_id, "plan_id": plan.plan_id}
    result = admit_abstract_direction_claims(**args)
    assert len(result["entries"]) == 1
    entry = result["entries"][0]
    assert entry["schema_version"] == "1.2.0"
    assert not entry["quantity_audit"]["can_state_magnitude"]
    assert not entry["magnitude_claim_authorized"] and not entry["target_claim_asserted"]
    assert entry["quantity_audit"]["status"] != "COMPLETE_IN_EVIDENCE_SPANS"
    assert verify_abstract_ledger_source(**args, reference=result["ledger_artifact"])["entries"] == result["entries"]
    assert admit_abstract_direction_claims(**args) == result
    view = build_abstract_report_view(**args, ledger_reference=result["ledger_artifact"])
    markdown = render_verified_abstract_report(**args, view=view)
    assert "Qualitative classification only; no effect magnitude is admitted" in markdown
    assert "Original questions answered: 0" in markdown
    assert len(sdk.calls) == 6 and len(fake.calls) == 3
    for field, value in (("magnitude_claim_authorized", True), ("target_claim_asserted", True),
                         ("statement", "The mechanism is established.")):
        bad = deepcopy(entry)
        bad[field] = value
        bad["record_id"] = _record_id(bad)
        with pytest.raises(ValueError):
            validate_abstract_entry(bad)
    bad = deepcopy(entry)
    bad["assessed_target_claim"] = "An unreviewed replacement claim"
    bad["record_id"] = _record_id(bad)
    with pytest.raises(ValueError, match="verified native source"):
        ClaimLedgerStore(caller.root).append(task_id=caller.task_id, entry=bad)
    review = review_abstract_report(caller, plan_id=plan.plan_id)
    workflow_id = review.get("workflow_id") or review["packet"]["workflow_id"]
    final = ResearchTaskTerminalDecisionWorkflow(caller.root).prepare_abstract(
        task_id=caller.task_id, report_workflow_id=workflow_id)
    assert final["packet"]["source"]["rendered_markdown"]
    assert not final["research_task_completed"]
    assert len(report_reviewer.calls) == 1


@pytest.mark.parametrize("change", ["omit", "magnitude", "numeric_policy"])
def test_policy_is_bound_to_exact_confirmation(tmp_path, symbols, change):
    caller, _, packet, _ = prepared_boundary(tmp_path, symbols, "1.6.0")
    if change == "omit":
        del packet["delivery_scope"]["admission_policy"]
    elif change == "magnitude":
        packet["delivery_scope"]["admission_policy"]["magnitude_claim_authorized"] = True
    else:
        packet["delivery_scope"]["admission_policy"]["numerical_claim_policy"] = "NO_GATE"
    with pytest.raises(ValueError, match="delivery scope differs"):
        validate_confirmation_packet(packet, runs_root=caller.root)


def test_old_scope_cannot_gain_qualitative_permission():
    assert not permits_qualitative({"schema_version": "0.2.0"})
    with pytest.raises(ValueError):
        permits_qualitative({"schema_version": "0.2.0", "admission_policy": qualitative_policy()})


def test_cli_does_not_upgrade_a_boundary_from_a_qualitative_flag(capsys):
    from pca_research_agent.cli import main

    assert main(["research", TEXT, "--qualitative-sources"]) == 2
    assert "new scoped-review boundary" in capsys.readouterr().out
    assert main(["research", TEXT, "--qualitative-sources", "--scoped-review",
                 "--confirmation-packet", "must-not-be-read.json"]) == 2
    assert "not a confirmation override" in capsys.readouterr().out
