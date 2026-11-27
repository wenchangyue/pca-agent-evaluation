"""Native E2n handoff checks, also exercised by the persisted mixed lifecycle."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator, ValidationError

from pca_research_agent.coordinator import ResearchTaskCoordinator
from pca_research_agent.planning.focus import research_question_graph_from_payload
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.task_completion.adjudication import ExecutionCoverageAdjudicator
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalError,
    DeliveryScopeApprovalWorkflow,
)
from pca_research_agent.task_completion.coverage import ExecutionCoverageEpochCapture
from pca_research_agent.task_completion.delivery_scope import DeliveryScopeContractError
from pca_research_agent.task_completion.evidence_delivery_scope import (
    EvidenceDeliveryScopeAdapter,
    EvidenceDeliveryScopeAdapterError,
)
from pca_research_agent.task_completion.store import DeliveryScopeContractStore
from pca_research_agent.task_completion.terminal import (
    ResearchTaskTerminalDecisionError,
    ResearchTaskTerminalDecisionWorkflow,
)
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_delivery_scope_contract import _proposal


def check_persisted_handoff(root, graph_payload):
    coordinator = ResearchTaskCoordinator(root)
    adapter = EvidenceDeliveryScopeAdapter(coordinator)
    prepared = adapter.prepare(task_id="host-evidence")
    assert prepared == adapter.prepare(task_id="host-evidence")
    assert ResearchPlanStore(root).plans(task_id="host-evidence") == ()
    assert prepared["context"]["root_plan"]["can_execute"] is False
    assert prepared["context"]["completion_evidence_imported"] is False
    with (
        patch.object(
            coordinator,
            "_project_state",
            return_value={"status": "CLAIM_DIRECTION_RESULT_ACCEPTED"},
        ),
        pytest.raises(EvidenceDeliveryScopeAdapterError, match="must precede"),
    ):
        adapter.prepare(task_id="host-evidence")
    graph = research_question_graph_from_payload(graph_payload)
    proposal = _proposal(
        graph, SimpleNamespace(plan_id=prepared["context"]["root_plan"]["plan_id"])
    )
    template_scope, template_delivery = proposal["scope_items"][0], proposal["delivery_items"][0]
    proposal["scope_items"], proposal["delivery_items"] = [], []
    for i, node in enumerate(graph.nodes):
        key = f"required_result_{i}"
        item, delivery = deepcopy(template_scope), deepcopy(template_delivery)
        item.update(question_node_id=node.node_id, required_delivery_keys=[key])
        item["expected_record_bindings"][0]["question_node_id"] = node.node_id
        delivery.update(delivery_key=key, source_question_node_ids=[node.node_id])
        proposal["scope_items"].append(item)
        proposal["delivery_items"].append(delivery)
    for damage in ("remove", "optional", "exclude", "wrong_plan"):
        reduced = deepcopy(proposal)
        if damage == "remove":
            reduced["scope_items"].pop()
        elif damage == "optional":
            reduced["scope_items"][0]["priority"] = "OPTIONAL"
        elif damage == "exclude":
            reduced["scope_items"][0]["disposition"] = "EXCLUDED"
        else:
            reduced["root_plan_id"] = "plan_0000000000000000"
        with pytest.raises(EvidenceDeliveryScopeAdapterError, match="every required"):
            adapter.compile_contract(
                task_id="host-evidence", source_sha256=prepared["source_sha256"], proposal=reduced
            )
    with pytest.raises(EvidenceDeliveryScopeAdapterError, match="source changed"):
        adapter.compile_contract(task_id="host-evidence", source_sha256="0" * 64, proposal=proposal)
    assert ResearchPlanStore(root).plans(task_id="host-evidence") == ()
    for damage in ("schema", "missing_delivery"):
        invalid = deepcopy(proposal)
        if damage == "schema":
            invalid.pop("proposed_by")
        else:
            invalid["scope_items"][0]["required_delivery_keys"] = ["missing_delivery"]
        with pytest.raises(DeliveryScopeContractError):
            adapter.compile_contract(
                task_id="host-evidence", source_sha256=prepared["source_sha256"], proposal=invalid
            )
    assert ResearchPlanStore(root).plans(task_id="host-evidence") == ()
    authoring = adapter.prepare_authoring(
        task_id="host-evidence", proposer_id=proposal["proposed_by"],
    )
    assert authoring == adapter.prepare_authoring(
        task_id="host-evidence", proposer_id=proposal["proposed_by"],
    )
    assert authoring["packet"]["live_model_access_authorized"] is False
    assert authoring["packet"]["context"] == prepared["context"]
    assert "scope_items" in authoring["packet"]["response_schema"]["required"]
    assert authoring["packet"]["source_type"] == "EVIDENCE_ENTRY"
    packet_schema = json.loads((Path(__file__).resolve().parents[2] / "schemas"
        / "evidence_delivery_scope_authoring_packet.schema.json").read_text())
    validator = Draft202012Validator(packet_schema)
    validator.validate(authoring["packet"])
    for key, value in (("source_type", "FOCUSED_PLAN"), ("execution_authorized", True),
                       ("live_model_access_authorized", True),
                       ("coordinator_adoption_required", False),
                       ("focused_plan_compilation_id", "invented")):
        damaged = deepcopy(authoring["packet"])
        damaged[key] = value
        with pytest.raises(ValidationError):
            validator.validate(damaged)
    for key in ("decomposition_artifact", "evidence_entry_artifact", "control_revision"):
        damaged = deepcopy(authoring["packet"])
        del damaged["context"][key]
        with pytest.raises(ValidationError):
            validator.validate(damaged)
    with pytest.raises(EvidenceDeliveryScopeAdapterError, match="context changed"):
        adapter.compile_authored_contract(
            task_id="host-evidence", proposer_id="different-expected-proposer",
            authoring_sha256=authoring["authoring_sha256"], proposal=proposal,
        )
    wrong_proposer = deepcopy(proposal)
    wrong_proposer["proposed_by"] = "another-proposer"
    for digest, authored in (("0" * 64, proposal),
                             (authoring["authoring_sha256"], wrong_proposer)):
        with pytest.raises(EvidenceDeliveryScopeAdapterError):
            adapter.compile_authored_contract(
                task_id="host-evidence", proposer_id=proposal["proposed_by"],
                authoring_sha256=digest, proposal=authored,
            )
    assert ResearchPlanStore(root).plans(task_id="host-evidence") == ()
    result = adapter.compile_authored_contract(
        task_id="host-evidence", proposer_id=proposal["proposed_by"],
        authoring_sha256=authoring["authoring_sha256"], proposal=proposal,
    )
    assert result["contract"]["status"] == "PROPOSED"
    assert result["completion_evidence_imported"] is False
    assert {s["question_node_id"] for s in result["contract"]["scope_items"]} == {
        n.node_id for n in graph.nodes
    }
    assert all(
        s["priority"] == "REQUIRED" and s["disposition"] == "INCLUDED"
        for s in result["contract"]["scope_items"]
    )
    plans = ResearchPlanStore(root).plans(task_id="host-evidence")
    assert len(plans) == 1 and not plans[0].can_execute
    repeated = adapter.compile_contract(
        task_id="host-evidence", source_sha256=prepared["source_sha256"], proposal=proposal
    )
    assert repeated["contract"]["root_plan_id"] == result["contract"]["root_plan_id"]
    assert len(ResearchPlanStore(root).plans(task_id="host-evidence")) == 1
    # Native E2n persistence/review must work with a real Evidence-derived root,
    # without a fabricated focused compilation or a Coordinator permission grant.
    before = coordinator.inspect(task_id="host-evidence")
    stored = DeliveryScopeContractStore(root).persist(contract=result["contract"])
    workflow = DeliveryScopeApprovalWorkflow(root)
    with pytest.raises(EvidenceDeliveryScopeAdapterError, match="source changed"):
        adapter.prepare_review(
            task_id="host-evidence", source_sha256="0" * 64,
            delivery_scope_contract_id=stored.delivery_scope_contract_id,
        )
    for damage in ("root", "decomposition", "optional", "excluded", "missing"):
        altered = deepcopy(stored.contract)
        if damage == "root":
            altered["root_plan_id"] = "plan_0000000000000000"
        elif damage == "decomposition":
            altered["decomposition_bundle_id"] = "another-decomposition"
        elif damage == "optional":
            altered["scope_items"][0]["priority"] = "OPTIONAL"
        elif damage == "excluded":
            altered["scope_items"][0]["disposition"] = "EXCLUDED"
        else:
            altered["scope_items"].pop()
        with (
            patch.object(coordinator._delivery_scope_contracts, "load",
                         return_value=SimpleNamespace(contract=altered)),
            patch.object(coordinator._delivery_scope_approval, "prepare") as review_prepare,
            pytest.raises(EvidenceDeliveryScopeAdapterError, match="current Evidence source"),
        ):
            adapter.prepare_review(
                task_id="host-evidence", source_sha256=prepared["source_sha256"],
                delivery_scope_contract_id=stored.delivery_scope_contract_id,
            )
        review_prepare.assert_not_called()
    approval = adapter.prepare_review(
        task_id="host-evidence",
        source_sha256=prepared["source_sha256"],
        delivery_scope_contract_id=stored.delivery_scope_contract_id,
    )
    assert approval["status"] == "DELIVERY_SCOPE_INDEPENDENT_REVIEW_REQUIRED"
    assert approval["coordinator_adoption_required"] is True
    assert approval["execution_authorized"] is False
    replay = adapter.prepare_review(
        task_id="host-evidence", source_sha256=prepared["source_sha256"],
        delivery_scope_contract_id=stored.delivery_scope_contract_id,
    )
    assert replay["workflow_id"] == approval["workflow_id"]
    with pytest.raises(DeliveryScopeApprovalError):
        workflow.confirm_researcher_decision(
            task_id="host-evidence", workflow_id=approval["workflow_id"],
            researcher_decision=_decision(),
        )
    workflow.finalize_review(
        task_id="host-evidence", workflow_id=approval["workflow_id"],
        scientific_review=_review(),
    )
    terminal = workflow.confirm_researcher_decision(
        task_id="host-evidence", workflow_id=approval["workflow_id"],
        researcher_decision=_decision(),
    )
    assert terminal["status"] == "DELIVERY_SCOPE_APPROVED"
    epoch = ExecutionCoverageEpochCapture(root).capture(
        task_id="host-evidence",
        delivery_scope_contract_id=stored.delivery_scope_contract_id,
    )
    matrix = ExecutionCoverageAdjudicator(root).adjudicate(
        task_id="host-evidence", coverage_epoch_id=epoch.coverage_epoch_id,
    )
    assert matrix.matrix["status"] == "BLOCKED"
    terminal_workflow = ResearchTaskTerminalDecisionWorkflow(root)
    terminal_packet = terminal_workflow.prepare(
        task_id="host-evidence", coverage_matrix_id=matrix.coverage_matrix_id,
    )
    assert terminal_packet["status"] == "RESEARCH_TASK_TERMINAL_DECISION_REQUIRED"
    assert terminal_packet["nonterminal_status"] == "BLOCKED"
    assert "APPROVE_COMPLETE" not in terminal_packet["eligible_actions"]
    assert terminal_packet["completion_packet"]["report_source"] is None
    packet = terminal_packet["completion_packet"]
    for field, value in (
        ("sha256", "0" * 64), ("artifact_type", "research_report"),
        ("media_type", "application/json"), ("byte_size", -1),
    ):
        damaged = deepcopy(packet)
        damaged["plan_event_bindings"][0]["event_log_snapshot_artifact"][field] = value
        with pytest.raises(ResearchTaskTerminalDecisionError):
            terminal_workflow.store._validate_schema(
                damaged, "research_task_completion_packet.schema.json",
            )
    damaged = deepcopy(packet)
    damaged["source_artifacts"][0]["byte_size"] = 0
    with pytest.raises(ResearchTaskTerminalDecisionError):
        terminal_workflow.store._validate_schema(
            damaged, "research_task_completion_packet.schema.json",
        )
    after = coordinator.inspect(task_id="host-evidence")
    assert after["permissions"] == before["permissions"]
    assert after["control_revision"] == before["control_revision"]
    assert not ResearchPlanStore(root).plans(task_id="host-evidence")[0].can_execute
    assert (
        coordinator.inspect(task_id="host-evidence")["status"]
        == "EVIDENCE_ENTRY_RESEARCHER_DECISION_REQUIRED"
    )


@pytest.mark.parametrize("version", ["m4a-0.1.0", "m5-0.2.0", "m5-0.3.0"])
def test_unadopted_task_cannot_create_handoff(tmp_path, version):
    coordinator = ResearchTaskCoordinator(tmp_path)
    coordinator.start(
        task_id="empty",
        raw_request="What is NEPC in prostate cancer?",
        coordinator_contract_version=version,
    )
    with pytest.raises(EvidenceDeliveryScopeAdapterError):
        EvidenceDeliveryScopeAdapter(coordinator).prepare(task_id="empty")
    assert ResearchPlanStore(tmp_path).plans(task_id="empty") == ()
