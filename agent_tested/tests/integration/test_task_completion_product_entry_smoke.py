"""Product-entry smoke for the E2n proposal through alternative E2q outcomes.

The upstream E2l approval, E2m assembly, focused reviewed pre-E2n decomposition,
and READY plan are fixture-built in process.  The focused decomposition and plan
are persisted directly because this test does not cover the natural-input
focused-plan compilation path.
All E2n delivery-scope, E2o coverage, E2p report, E2q terminal, and current-state
actions use the real CLI.  The intervening analysis execution runs in process
through ``AnalysisPlanExecutor`` with an explicit synthetic AR-PFS completion
Capability and fake workflow. The AR evidence question stays bound to its actual
certainty claim; the synthetic stage adds no scientific analysis. This gate does
not test ``run-plan`` or production analysis resolution. The two E2q outcomes run
from copies of the same approved E2p state; they are alternative branches, not
sequential decisions on one task lineage.
Set ``PCA_RUN_PRODUCT_ENTRY_SMOKE=1`` to run this offline gate.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.cli import main
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.evidence.certainty import EvidenceCertaintyWorkflowStore
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.planning.builder import (
    CapabilitySelection,
    ResearchPlanBuilder,
)
from pca_research_agent.planning.executor import AnalysisPlanExecutor
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.review.service import ScientificReviewer
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_cross_source_inference_admission import SOURCE_TASK
from tests.unit.test_delivery_scope_approval import (
    _decision as _e2n_decision,
)
from tests.unit.test_delivery_scope_approval import _review as _e2n_review
from tests.unit.test_delivery_scope_contract import (
    _proposal as _delivery_scope_proposal,
)
from tests.unit.test_delivery_scope_contract import _ReviewClient
from tests.unit.test_integrated_research_report_assembly import _approved_e2l
from tests.unit.test_integrated_research_report_assembly import (
    _complete as _complete_e2m,
)
from tests.unit.test_integrated_research_report_assembly import (
    _prepared as _prepared_e2m,
)
from tests.unit.test_plan_execution_runtime import (
    _FakeRegistry,
    _finalize,
    _WorkflowFactory,
)
from tests.unit.test_research_task_report_workflow import (
    _decision as _e2p_decision,
)
from tests.unit.test_research_task_report_workflow import _review as _e2p_review
from tests.unit.test_research_task_terminal_decision import (
    _decision as _e2q_decision,
)
from tests.unit.test_research_task_terminal_decision import _real_report

SYNTHETIC_AR_CAPABILITY_ID = "pca.test_fixture.ar_pfs_completion"


def _synthetic_ar_completion_registry(runs_root: Path) -> CapabilityRegistry:
    """Bind the AR evidence fixture to a distinct synthetic completion adapter.

    The existing synthetic TP53 descriptor and its strict production selection
    policy are preserved. The added test-only descriptor requires AR in both
    intent and node question, plus an explicit PFS endpoint.
    """
    production = CapabilityRegistry()
    assert SYNTHETIC_AR_CAPABILITY_ID not in {
        item.capability_id for item in production.capabilities()
    }
    base, _ = synthetic_analysis_registries(runs_root)
    source_descriptor_path = base.registry_path / "tp53_pfs_survival.json"
    source_descriptor_bytes = source_descriptor_path.read_bytes()
    descriptor = json.loads(source_descriptor_bytes)
    descriptor.update(
        {
            "capability_id": SYNTHETIC_AR_CAPABILITY_ID,
            "name": "Synthetic AR-PFS completion fixture",
            "description": "Writes a synthetic stage for E2n-E2q control-flow tests; performs no survival analysis and supports no scientific claim.",
            "input_types": ["Synthetic local completion fixture"],
            "output_types": ["AnalysisStageManifest"],
            "prerequisites": ["synthetic_fixture_only"],
            "adapter": "tests.unit.test_plan_execution_runtime._FakeWorkflow",
            "workflow": "tests/integration/test_task_completion_product_entry_smoke.py",
            "tool_ids": [],
            "resource_ids": ["pca.test_fixture.synthetic_local_data"],
            "validator_ids": [
                "pca.analysis.artifact_integrity_validator",
                "pca.analysis.scientific_review_validator",
            ],
            "guardrail_ids": ["synthetic_fixture_only", "no_scientific_claim"],
            "network_required": False,
            "known_failure_modes": ["fixture_subject_mismatch", "fixture_endpoint_mismatch"],
            "test_evidence": ["tests/integration/test_task_completion_product_entry_smoke.py"],
            "availability_reason": "Available only in this temporary test registry; never a production scientific Capability.",
        }
    )
    _write_json(base.registry_path, "synthetic_ar_pfs_completion.json", descriptor)
    policy_path = base.selection_policy_registry_path
    policy = json.loads(policy_path.read_text())
    source_policy = next(
        entry for entry in policy["policies"] if entry["capability_id"] == "pca.survival.tp53_pfs"
    )
    policy["policies"].append(
        {
            **source_policy,
            "capability_id": SYNTHETIC_AR_CAPABILITY_ID,
            "required_all_subjects": ["AR"],
        }
    )
    _write_json(policy_path.parent, policy_path.name, policy)
    registry = CapabilityRegistry(
        registry_path=base.registry_path,
        playbook_registry_path=base.playbook_registry_path,
        selection_policy_registry_path=policy_path,
    )
    assert source_descriptor_path.read_bytes() == source_descriptor_bytes
    assert registry.selection_policy_for("pca.survival.tp53_pfs", "0.1.0") == (
        production.selection_policy_for("pca.survival.tp53_pfs", "0.1.0")
    )
    ar_policy = registry.selection_policy_for(SYNTHETIC_AR_CAPABILITY_ID, "0.1.0")
    assert ar_policy is not None
    assert ar_policy.required_all_subjects == ("AR",)
    assert ar_policy.subject_match_scope.value == "INTENT_AND_NODE_QUESTION"
    assert len(ar_policy.required_context) == 1
    endpoint = ar_policy.required_context[0]
    assert (endpoint.field, endpoint.allowed_values, endpoint.required_status.value) == (
        "clinical_endpoint",
        ("PFS",),
        "EXPLICIT",
    )
    return registry


def _write_json(directory: Path, name: str, payload: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return path


def _trace(stage: str) -> None:
    if os.environ.get("PCA_PRODUCT_ENTRY_SMOKE_TRACE") == "1":
        print(f"product-entry-smoke: {stage}", flush=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_snapshot(root: Path) -> tuple[tuple[str, str, int, int, int, str], ...]:
    entries: list[tuple[str, str, int, int, int, str]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        metadata = path.stat()
        is_directory = path.is_dir()
        entries.append(
            (
                relative,
                "directory" if is_directory else "file",
                metadata.st_mode,
                metadata.st_size,
                metadata.st_mtime_ns,
                "" if is_directory else _file_sha256(path),
            )
        )
    return tuple(entries)


def _run_cli(runs_root: Path, *arguments: str) -> dict[str, object]:
    stdout = StringIO()
    stderr = StringIO()
    argv = [*arguments, "--runs-root", str(runs_root), "--compact"]
    with redirect_stdout(stdout), redirect_stderr(stderr):
        exit_code = main(argv)
    if exit_code != 0:
        raise AssertionError(f"CLI failed with exit_code={exit_code}: {stderr.getvalue().strip()}")
    payload = json.loads(stdout.getvalue())
    if not isinstance(payload, dict):
        raise TypeError("CLI output is not a JSON object")
    return payload


def _read_state(
    runs_root: Path,
    *,
    expected_status: str,
    checkpoint: str,
) -> dict[str, object]:
    before = _tree_snapshot(runs_root)
    state = _run_cli(
        runs_root,
        "task-completion-state",
        "--task-id",
        SOURCE_TASK,
    )
    after = _tree_snapshot(runs_root)
    if before != after:
        raise AssertionError(f"current-state changed the runs tree at {checkpoint}")
    if state["status"] != expected_status:
        raise AssertionError(
            f"unexpected state at {checkpoint}: {state['status']} != {expected_status}"
        )
    return state


def _prepare_upstream_sources(workspace: Path):
    runs_root, e2l_manifest = _approved_e2l(workspace)
    e2m_workflow, e2m_prepared = _prepared_e2m(runs_root, e2l_manifest)
    e2m_terminal, _ = _complete_e2m(e2m_workflow, e2m_prepared)
    e2m_manifest = e2m_terminal["integrated_research_report_manifest"]

    latest = ClaimLedgerStore(runs_root).latest(task_id=SOURCE_TASK)
    if latest is None:
        raise AssertionError("upstream fixture did not create a ClaimLedger")
    record = next(
        item
        for item in latest[0]["entries"]
        if item["claim_record_type"] in {"SOURCE_EVIDENCE", "UNANSWERED"}
    )
    certainty = EvidenceCertaintyWorkflowStore(runs_root).load_manifest(
        task_id=SOURCE_TASK,
        workflow_id=str(record["source_certainty_workflow_id"]),
        certainty_id=str(record["source_certainty_id"]),
    )
    return runs_root, e2m_manifest, record, certainty


def _persist_plan_and_e2n_inputs(
    runs_root: Path,
    input_root: Path,
    *,
    certainty: dict[str, object],
    record: dict[str, object],
):
    request = DispatchRequest(raw_text="系统研究 AR 与前列腺癌 PFS 的预后关系。")
    graph = ScientificDecomposer().decompose(request, Dispatcher().dispatch(request))
    source = next(
        node for node in graph.nodes if "survival_analysis" in node.candidate_capability_classes
    )
    node = replace(
        source,
        candidate_capability_classes=("survival_analysis",),
        dependencies=(),
        question=str(certainty["target_claim"]),
    )
    focused = replace(graph, nodes=(node,), edges=())
    review = ScientificReviewer(_ReviewClient()).review(focused)
    decomposition = TaskDecompositionBundleStore(runs_root).persist(
        task_id=SOURCE_TASK,
        intent=focused.intent,
        question_graph=focused,
        scientific_review=review,
        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
    )
    capability_registry = _synthetic_ar_completion_registry(runs_root)
    plan = ResearchPlanBuilder(capability_registry).build(
        task_id=SOURCE_TASK,
        graph=focused,
        review=review,
        selections=(
            CapabilitySelection(
                node_id=node.node_id,
                capability_id=SYNTHETIC_AR_CAPABILITY_ID,
                version="0.1.0",
            ),
        ),
        experimental_approvals=(f"{SYNTHETIC_AR_CAPABILITY_ID}@0.1.0",),
    )
    assert plan.status.value == "READY" and plan.can_execute
    ResearchPlanStore(runs_root).persist(plan)

    proposal = _delivery_scope_proposal(focused, plan)
    proposal["proposal_reason"] = (
        "Bind the AR-PFS evidence question for synthetic task-completion testing."
    )
    binding = proposal["scope_items"][0]["expected_record_bindings"][0]
    binding.update(
        {
            "claim_record_type": record["claim_record_type"],
            "producer_type": "CERTAINTY_WORKFLOW",
            "join_fields": [
                "claim_record.source_certainty_workflow_id",
                "certainty_manifest.workflow_id",
                "claim_record.source_certainty_id",
                "certainty_manifest.certainty_id",
                "scope_item.question",
                "certainty_manifest.target_claim",
                "claim_record.scope",
                "certainty_packet.synthesis_target",
            ],
        }
    )
    delivery = proposal["delivery_items"][0]
    proposal["scope_items"][0]["required_delivery_keys"] = ["ar_pfs_evidence"]
    delivery["delivery_key"] = "ar_pfs_evidence"
    delivery["delivery_type"] = "EVIDENCE_SYNTHESIS"
    delivery["description"] = (
        "Reviewed AR-PFS evidence record; synthetic completion execution makes no scientific claim."
    )
    delivery["required_artifact_types"] = ["evidence_certainty_manifest"]
    delivery["required_validator_ids"] = []
    delivery["acceptance_criteria"] = [
        {
            "criterion_key": "one_evidence_record",
            "criterion_type": "MINIMUM_COUNT",
            "target": record["claim_record_type"],
            "operator": "GTE",
            "expected_value": 1,
        }
    ]
    proposal_path = _write_json(input_root, "delivery_scope_proposal.json", proposal)
    return decomposition, plan, proposal_path, capability_registry


def run_product_entry_smoke(workspace: Path) -> dict[str, object]:
    input_root = workspace / "inputs"
    base_workspace = workspace / "base_workspace"
    base_workspace.mkdir(parents=True)
    runs_root, e2m_manifest, record, certainty = _prepare_upstream_sources(base_workspace)
    decomposition, plan, proposal_path, capability_registry = _persist_plan_and_e2n_inputs(
        runs_root,
        input_root,
        certainty=certainty,
        record=record,
    )

    checkpoints: list[dict[str, object]] = []

    def checkpoint(root: Path, stage: str, expected: str) -> dict[str, object]:
        state = _read_state(
            root,
            expected_status=expected,
            checkpoint=stage,
        )
        checkpoints.append(
            {
                "stage": stage,
                "status": state["status"],
                "next_action": state["next_action"],
            }
        )
        _trace(stage)
        return state

    checkpoint(runs_root, "FOCUSED_UPSTREAM_FIXTURE_PERSISTED", "NOT_STARTED")
    proposed = _run_cli(
        runs_root,
        "propose-initial-delivery-scope",
        "--task-id",
        SOURCE_TASK,
        "--decomposition-bundle-id",
        decomposition.decomposition_bundle_id,
        "--proposal-file",
        str(proposal_path),
    )
    contract_id = str(proposed["delivery_scope_contract_id"])
    checkpoint(runs_root, "DELIVERY_SCOPE_PROPOSED", "DELIVERY_SCOPE_APPROVAL_REQUIRED")

    approval = _run_cli(
        runs_root,
        "prepare-delivery-scope-approval",
        "--task-id",
        SOURCE_TASK,
        "--delivery-scope-contract-id",
        contract_id,
    )
    e2n_review_path = _write_json(input_root, "e2n_review.json", _e2n_review())
    _run_cli(
        runs_root,
        "review-delivery-scope",
        "--task-id",
        SOURCE_TASK,
        "--workflow-id",
        str(approval["workflow_id"]),
        "--review-file",
        str(e2n_review_path),
    )
    e2n_decision_path = _write_json(
        input_root,
        "e2n_decision.json",
        _e2n_decision(),
    )
    _run_cli(
        runs_root,
        "decide-delivery-scope",
        "--task-id",
        SOURCE_TASK,
        "--workflow-id",
        str(approval["workflow_id"]),
        "--decision-file",
        str(e2n_decision_path),
    )
    checkpoint(runs_root, "DELIVERY_SCOPE_APPROVED", "COVERAGE_EPOCH_REQUIRED")

    capability_id = plan.nodes[0].capability_id
    executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
        _FakeRegistry({capability_id: _WorkflowFactory(capability_id, [None])}),
        capability_registry=capability_registry,
    )
    for plan_node in sorted(plan.nodes, key=lambda item: len(item.dependencies)):
        stage = executor.execute(
            runs_root=runs_root,
            task_id=SOURCE_TASK,
            plan_id=plan.plan_id,
            work_node_id=plan_node.work_node_id,
            delivery_scope_contract_id=contract_id,
        )
        _finalize(
            root=runs_root,
            task_id=SOURCE_TASK,
            analysis_id=str(stage["analysis_id"]),
        )
        executor.reconcile_analysis_review(
            runs_root=runs_root,
            task_id=SOURCE_TASK,
            analysis_id=str(stage["analysis_id"]),
        )

    epoch = _run_cli(
        runs_root,
        "capture-execution-coverage-epoch",
        "--task-id",
        SOURCE_TASK,
        "--delivery-scope-contract-id",
        contract_id,
        "--e2m-workflow-id",
        str(e2m_manifest["workflow_id"]),
        "--e2m-assembly-id",
        str(e2m_manifest["assembly_id"]),
    )
    checkpoint(runs_root, "COVERAGE_EPOCH_CAPTURED", "COVERAGE_ADJUDICATION_REQUIRED")

    matrix = _run_cli(
        runs_root,
        "adjudicate-execution-coverage",
        "--task-id",
        SOURCE_TASK,
        "--coverage-epoch-id",
        str(epoch["coverage_epoch_id"]),
    )
    if matrix["coverage_status"] != "READY_FOR_COMPLETE_REPORT_WRITING":
        raise AssertionError("smoke matrix is not ready for complete report writing")
    checkpoint(runs_root, "COVERAGE_ADJUDICATED", "REPORT_REQUIRED")

    writing = _run_cli(
        runs_root,
        "capture-report-writing-inputs",
        "--task-id",
        SOURCE_TASK,
        "--coverage-matrix-id",
        str(matrix["coverage_matrix_id"]),
    )
    report = _real_report(writing["writing_packet"])
    report["generated_at_utc"] = writing["writing_packet"]["captured_at_utc"]
    report.pop("report_id")
    report_path = _write_json(input_root, "e2p_report.json", report)
    submitted = _run_cli(
        runs_root,
        "submit-research-task-report",
        "--task-id",
        SOURCE_TASK,
        "--report-writing-packet-id",
        str(writing["report_writing_packet_id"]),
        "--proposer-id",
        "product-entry-smoke-writer",
        "--report-file",
        str(report_path),
    )
    e2p_review_path = _write_json(
        input_root,
        "e2p_review.json",
        _e2p_review(submitted["review_contract"]),
    )
    _run_cli(
        runs_root,
        "review-research-task-report",
        "--task-id",
        SOURCE_TASK,
        "--workflow-id",
        str(submitted["workflow_id"]),
        "--review-file",
        str(e2p_review_path),
    )
    e2p_decision_path = _write_json(
        input_root,
        "e2p_decision.json",
        _e2p_decision(),
    )
    report_terminal = _run_cli(
        runs_root,
        "decide-research-task-report",
        "--task-id",
        SOURCE_TASK,
        "--workflow-id",
        str(submitted["workflow_id"]),
        "--decision-file",
        str(e2p_decision_path),
    )
    terminal_state = checkpoint(
        runs_root,
        "REPORT_APPROVED",
        "TERMINAL_DECISION_REQUIRED",
    )
    if terminal_state["report"]["result_id"] != report_terminal["result_id"]:
        raise AssertionError("current-state did not return the approved E2p result")

    continue_root = workspace / "continue_branch"
    completed_root = workspace / "completed_branch"
    shutil.copytree(runs_root, continue_root)
    shutil.copytree(runs_root, completed_root)

    def prepare_terminal(root: Path) -> dict[str, object]:
        return _run_cli(
            root,
            "prepare-task-terminal",
            "--task-id",
            SOURCE_TASK,
            "--coverage-matrix-id",
            str(matrix["coverage_matrix_id"]),
            "--report-workflow-id",
            str(report_terminal["workflow_id"]),
            "--report-result-id",
            str(report_terminal["result_id"]),
        )

    continue_prepared = prepare_terminal(continue_root)
    continue_decision = _write_json(
        input_root,
        "e2q_continue_decision.json",
        _e2q_decision("CONTINUE_OR_REPLAN"),
    )
    continued = _run_cli(
        continue_root,
        "decide-task-terminal",
        "--task-id",
        SOURCE_TASK,
        "--workflow-id",
        str(continue_prepared["workflow_id"]),
        "--decision-file",
        str(continue_decision),
    )
    continued_state = _read_state(
        continue_root,
        expected_status="TERMINAL_DECISION_REQUIRED",
        checkpoint="CONTINUE_OR_REPLAN_RECORDED",
    )
    _trace("CONTINUE_OR_REPLAN_RECORDED")
    completed_prepared = prepare_terminal(completed_root)
    completed_decision = _write_json(
        input_root,
        "e2q_complete_decision.json",
        _e2q_decision("APPROVE_COMPLETE"),
    )
    completed = _run_cli(
        completed_root,
        "decide-task-terminal",
        "--task-id",
        SOURCE_TASK,
        "--workflow-id",
        str(completed_prepared["workflow_id"]),
        "--decision-file",
        str(completed_decision),
    )
    completed_state = _read_state(
        completed_root,
        expected_status="TERMINAL",
        checkpoint="COMPLETED_TERMINAL_RECORDED",
    )
    _trace("COMPLETED_TERMINAL_RECORDED")
    return {
        "task_id": SOURCE_TASK,
        "decomposition_bundle_id": decomposition.decomposition_bundle_id,
        "plan_id": plan.plan_id,
        "delivery_scope_contract_id": contract_id,
        "coverage_epoch_id": epoch["coverage_epoch_id"],
        "coverage_matrix_id": matrix["coverage_matrix_id"],
        "report_workflow_id": report_terminal["workflow_id"],
        "report_result_id": report_terminal["result_id"],
        "checkpoints": checkpoints,
        "continue_branch": {
            "decision_status": continued["status"],
            "terminal_created": continued["terminal_created"],
            "current_state": continued_state["status"],
            "next_action": continued_state["next_action"],
        },
        "terminal_branch": {
            "decision_status": completed["status"],
            "terminal_decision_id": completed["terminal_decision_id"],
            "current_state": completed_state["status"],
            "next_action": completed_state["next_action"],
        },
    }


@unittest.skipUnless(
    os.environ.get("PCA_RUN_PRODUCT_ENTRY_SMOKE") == "1",
    "set PCA_RUN_PRODUCT_ENTRY_SMOKE=1 to run the product-entry smoke",
)
class TaskCompletionProductEntrySmokeTests(unittest.TestCase):
    def test_cli_chain_reaches_continue_and_completed_branches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = run_product_entry_smoke(Path(directory))

        self.assertEqual(result["continue_branch"]["decision_status"], "ACTIVE")
        self.assertFalse(result["continue_branch"]["terminal_created"])
        self.assertEqual(
            result["continue_branch"]["current_state"],
            "TERMINAL_DECISION_REQUIRED",
        )
        self.assertEqual(
            result["continue_branch"]["next_action"],
            "PREPARE_RESEARCH_TASK_TERMINAL_DECISION",
        )
        self.assertEqual(result["terminal_branch"]["decision_status"], "COMPLETED")
        self.assertEqual(result["terminal_branch"]["current_state"], "TERMINAL")
        self.assertEqual(result["terminal_branch"]["next_action"], "NONE")
        self.assertEqual(
            [checkpoint["next_action"] for checkpoint in result["checkpoints"]],
            [
                "PROPOSE_INITIAL_DELIVERY_SCOPE",
                "COMPLETE_DELIVERY_SCOPE_APPROVAL",
                "CAPTURE_EXECUTION_COVERAGE_EPOCH",
                "ADJUDICATE_EXECUTION_COVERAGE",
                "CAPTURE_REPORT_WRITING_INPUTS",
                "PREPARE_RESEARCH_TASK_TERMINAL_DECISION",
            ],
        )


if __name__ == "__main__":
    unittest.main()
