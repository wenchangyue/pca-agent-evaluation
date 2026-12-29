from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jsonschema

from pca_research_agent.cli import main as cli_main
from pca_research_agent.planning import store as plan_store_module
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanEdge,
    PlanStatus,
    ReplanTrigger,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
)
from pca_research_agent.planning.replanner import (
    ReplanRequest,
    ResearchPlanReplanError,
    ResearchPlanReplanner,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIRST_ID = "work_1111111111111111"
SECOND_ID = "work_2222222222222222"
THIRD_ID = "work_3333333333333333"
FOURTH_ID = "work_4444444444444444"


def _node(
    work_node_id: str,
    *,
    question: str | None = None,
    dependencies: tuple[str, ...] = (),
    status: WorkNodeStatus = WorkNodeStatus.READY,
) -> WorkNode:
    return WorkNode(
        work_node_id=work_node_id,
        question_node_id=f"question_{work_node_id[-4:]}",
        question=question or f"Analyze {work_node_id}.",
        capability_class="test_analysis",
        capability_id=f"pca.test.{work_node_id[-4:]}",
        capability_version="0.1.0",
        maturity="AVAILABLE",
        execution_mode="LOCAL_PYTHON",
        adapter="tests.fixture",
        workflow=f"workflow_{work_node_id[-4:]}",
        dependencies=dependencies,
        input_types=("research_question",),
        output_types=("analysis_stage",),
        prerequisites=(),
        validator_ids=("test-validator",),
        guardrail_ids=("test-guardrail",),
        network_required=False,
        approval_status=(
            "APPROVED"
            if status is WorkNodeStatus.READY
            else "EXPERIMENTAL_APPROVAL_REQUIRED"
        ),
        status=status,
    )


def _plan(
    task_id: str,
    *,
    nodes: tuple[WorkNode, ...] | None = None,
    graph_id: str = "graph_root",
    blocked: bool = False,
) -> ResearchPlanGraph:
    selected = nodes or (_node(FIRST_ID), _node(SECOND_ID, dependencies=(FIRST_ID,)))
    edges = tuple(
        PlanEdge(source=dependency, target=node.work_node_id)
        for node in selected
        for dependency in node.dependencies
    )
    return ResearchPlanGraph(
        schema_version="1.0.0",
        task_id=task_id,
        plan_id="plan_0123456789abcdef",
        plan_version=1,
        graph_id=graph_id,
        review_id=f"review_{graph_id}",
        retrieval_id=f"retrieval_{graph_id}",
        registry_version="test",
        status=PlanStatus.BLOCKED if blocked else PlanStatus.READY,
        next_stage="CAPABILITY_APPROVAL" if blocked else "EXECUTION",
        nodes=selected,
        edges=edges,
        global_stop_conditions=("Stop on failed validation.",),
        coverage_budget=CoverageBudget(
            question_node_count=len(selected),
            covered_question_node_count=len(selected),
            requested_capability_class_count=len(selected),
            covered_capability_class_count=len(selected),
        ),
        warnings=("Approval required.",) if blocked else (),
        can_execute=not blocked,
    )


def _candidate(source: ResearchPlanGraph, suffix: str = "v2") -> ResearchPlanGraph:
    first = replace(source.nodes[0], question=f"Revised question {suffix}.")
    return _plan(
        source.task_id,
        nodes=(first, *source.nodes[1:]),
        graph_id=f"graph_{suffix}",
    )


def _request(
    source: ResearchPlanGraph,
    *,
    trigger: ReplanTrigger = ReplanTrigger.USER_CHANGE,
    source_work_node_id: str | None = None,
) -> ReplanRequest:
    return ReplanRequest(
        task_id=source.task_id,
        source_plan_id=source.plan_id,
        trigger=trigger,
        reason="The approved research question changed.",
        requested_by="test-user",
        source_work_node_id=source_work_node_id,
    )


class ResearchPlanReplannerTests(unittest.TestCase):
    def test_plan_bundle_publish_is_atomic_when_second_file_write_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan("plan-atomic-publish")
            store = ResearchPlanStore(root)
            original_write = plan_store_module._write_private

            def fail_index(path: Path, content: bytes) -> None:
                if path.name == "artifact_index.json":
                    raise OSError("Synthetic second-file failure")
                original_write(path, content)

            with (
                patch.object(
                    plan_store_module,
                    "_write_private",
                    side_effect=fail_index,
                ),
                self.assertRaisesRegex(
                    ResearchPlanStoreError,
                    "atomically persist ResearchPlanGraph",
                ),
            ):
                store.persist(source)

            plans_root = root / source.task_id / "plans"
            self.assertFalse((plans_root / source.plan_id).exists())
            self.assertEqual(
                tuple(plans_root.glob(".plan_staging_*")),
                (),
            )
            store.persist(source)
            self.assertEqual(
                store.load(task_id=source.task_id, plan_id=source.plan_id),
                source,
            )

    def test_v1_to_v2_is_immutable_schema_valid_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan("replan-version")
            store = ResearchPlanStore(root)
            store.persist(source)
            source_path = (
                root
                / source.task_id
                / "plans"
                / source.plan_id
                / "research_plan_graph.json"
            )
            before = source_path.read_bytes()
            before_hash = hashlib.sha256(before).hexdigest()
            replanner = ResearchPlanReplanner(root)
            candidate = _candidate(source)

            revised = replanner.revise(
                request=_request(source),
                candidate_plan=candidate,
            )
            repeated = replanner.revise(
                request=_request(source),
                candidate_plan=candidate,
            )

            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "research_plan_graph_v2.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(revised.to_dict(), schema)
            self.assertEqual(revised, repeated)
            self.assertEqual(revised.schema_version, "2.0.0")
            self.assertEqual(revised.plan_version, 2)
            self.assertEqual(revised.parent_plan_id, source.plan_id)
            self.assertEqual(revised.parent_plan_version, 1)
            self.assertRegex(revised.plan_series_id or "", r"^series_[0-9a-f]{16}$")
            self.assertEqual(source_path.read_bytes(), before)
            self.assertEqual(
                hashlib.sha256(source_path.read_bytes()).hexdigest(),
                before_hash,
            )
            self.assertEqual(
                store.load(task_id=source.task_id, plan_id=source.plan_id),
                source,
            )

    def test_v2_to_v3_preserves_series_and_rejects_stale_fork(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan("replan-chain")
            ResearchPlanStore(root).persist(source)
            replanner = ResearchPlanReplanner(root)
            v2 = replanner.revise(
                request=_request(source),
                candidate_plan=_candidate(source, "v2"),
            )
            v3 = replanner.revise(
                request=_request(v2, trigger=ReplanTrigger.NEW_EVIDENCE),
                candidate_plan=_candidate(v2, "v3"),
            )

            self.assertEqual(v3.plan_version, 3)
            self.assertEqual(v3.parent_plan_id, v2.plan_id)
            self.assertEqual(v3.parent_plan_version, 2)
            self.assertEqual(v3.plan_series_id, v2.plan_series_id)
            with self.assertRaisesRegex(ResearchPlanReplanError, "stale"):
                replanner.revise(
                    request=_request(source),
                    candidate_plan=_candidate(source, "different-fork"),
                )

    def test_change_summary_covers_added_removed_modified_and_retained(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan(
                "replan-diff",
                nodes=(_node(FIRST_ID), _node(SECOND_ID), _node(THIRD_ID)),
            )
            ResearchPlanStore(root).persist(source)
            candidate = _plan(
                source.task_id,
                nodes=(
                    _node(FIRST_ID),
                    _node(SECOND_ID, question="Modified question."),
                    _node(FOURTH_ID),
                ),
                graph_id="graph_diff",
            )
            revised = ResearchPlanReplanner(root).revise(
                request=_request(source),
                candidate_plan=candidate,
            )
            summary = revised.change_summary
            self.assertIsNotNone(summary)
            assert summary is not None
            self.assertEqual(summary.added_work_node_ids, (FOURTH_ID,))
            self.assertEqual(summary.removed_work_node_ids, (THIRD_ID,))
            self.assertEqual(summary.modified_work_node_ids, (SECOND_ID,))
            self.assertEqual(summary.retained_work_node_ids, (FIRST_ID,))

    def test_failure_trigger_requires_failed_state_and_records_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan("replan-failure", nodes=(_node(FIRST_ID),))
            ResearchPlanStore(root).persist(source)
            replanner = ResearchPlanReplanner(root)
            request = _request(
                source,
                trigger=ReplanTrigger.WORK_NODE_FAILURE,
                source_work_node_id=FIRST_ID,
            )
            with self.assertRaisesRegex(ResearchPlanReplanError, "failed or blocked"):
                replanner.revise(
                    request=request,
                    candidate_plan=_candidate(source),
                )

            execution = PlanExecutionStore(root)
            started, _ = execution.start_attempt(
                plan=source,
                work_node_id=FIRST_ID,
            )
            failed_event, failed_state = execution.record_execution_failed(
                plan=source,
                work_node_id=FIRST_ID,
                attempt_id=started.attempt_id,
                error_code="TEST_FAILURE",
                error_message="Synthetic failure.",
            )
            self.assertEqual(
                failed_state.status,
                WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            )
            revised = replanner.revise(
                request=request,
                candidate_plan=_candidate(source),
            )
            self.assertEqual(revised.source_work_node_id, FIRST_ID)
            self.assertEqual(revised.source_last_event_id, failed_event.event_id)

    def test_triggering_work_node_is_part_of_revision_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            blocked_nodes = (
                _node(FIRST_ID, status=WorkNodeStatus.BLOCKED),
                _node(SECOND_ID, status=WorkNodeStatus.BLOCKED),
            )
            source = _plan(
                "replan-trigger-node",
                nodes=blocked_nodes,
                blocked=True,
            )
            ResearchPlanStore(root).persist(source)
            replanner = ResearchPlanReplanner(root)
            candidate = _plan(
                source.task_id,
                nodes=(
                    _node(FIRST_ID, question="Approved first node."),
                    _node(SECOND_ID),
                ),
                graph_id="graph_trigger_node",
            )
            first_request = _request(
                source,
                trigger=ReplanTrigger.WORK_NODE_FAILURE,
                source_work_node_id=FIRST_ID,
            )
            revised = replanner.revise(
                request=first_request,
                candidate_plan=candidate,
            )
            self.assertEqual(revised.source_work_node_id, FIRST_ID)
            second_request = replace(
                first_request,
                source_work_node_id=SECOND_ID,
            )
            with self.assertRaisesRegex(ResearchPlanReplanError, "stale"):
                replanner.revise(
                    request=second_request,
                    candidate_plan=candidate,
                )

    def test_top_level_runtime_route_change_is_not_substantive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            candidate = _plan("replan-noop")
            source = replace(
                candidate,
                status=PlanStatus.BLOCKED,
                next_stage="CAPABILITY_GAP_RESOLUTION",
                warnings=("Runtime route changed.",),
                can_execute=False,
            )
            ResearchPlanStore(root).persist(source)
            with self.assertRaisesRegex(
                ResearchPlanReplanError,
                "substantive change",
            ):
                ResearchPlanReplanner(root).revise(
                    request=_request(source),
                    candidate_plan=candidate,
                )

    def test_running_source_rejected_and_blocked_source_is_inspectable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            running = _plan("replan-running", nodes=(_node(FIRST_ID),))
            ResearchPlanStore(root).persist(running)
            PlanExecutionStore(root).start_attempt(
                plan=running,
                work_node_id=FIRST_ID,
            )
            with self.assertRaisesRegex(ResearchPlanReplanError, "RUNNING"):
                ResearchPlanReplanner(root).revise(
                    request=_request(running),
                    candidate_plan=_candidate(running),
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            blocked_node = _node(FIRST_ID, status=WorkNodeStatus.BLOCKED)
            blocked = _plan(
                "replan-blocked",
                nodes=(blocked_node,),
                blocked=True,
            )
            ResearchPlanStore(root).persist(blocked)
            state = PlanExecutionStore(root).state(
                task_id=blocked.task_id,
                plan_id=blocked.plan_id,
            )
            self.assertEqual(state.node(FIRST_ID).status, WorkNodeRuntimeStatus.BLOCKED)
            revised = ResearchPlanReplanner(root).revise(
                request=_request(blocked),
                candidate_plan=_plan(
                    blocked.task_id,
                    nodes=(_node(FIRST_ID, question="Approved revision."),),
                    graph_id="graph_unblocked",
                ),
            )
            self.assertEqual(revised.plan_version, 2)

    def test_superseded_plan_cannot_start_but_new_plan_can(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan("replan-superseded", nodes=(_node(FIRST_ID),))
            ResearchPlanStore(root).persist(source)
            revised = ResearchPlanReplanner(root).revise(
                request=_request(source),
                candidate_plan=_candidate(source),
            )
            execution = PlanExecutionStore(root)
            with self.assertRaisesRegex(PlanExecutionError, "superseded"):
                execution.start_attempt(plan=source, work_node_id=FIRST_ID)
            started, state = execution.start_attempt(
                plan=revised,
                work_node_id=FIRST_ID,
            )
            self.assertRegex(started.event_id, r"^plan_event_[0-9a-f]{16}$")
            self.assertEqual(state.status, WorkNodeRuntimeStatus.RUNNING)

    def test_competing_revisions_create_only_one_child(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan("replan-concurrent")
            store = ResearchPlanStore(root)
            store.persist(source)
            candidates = (
                _candidate(source, "concurrent-a"),
                _candidate(source, "concurrent-b"),
            )

            def revise(candidate: ResearchPlanGraph) -> ResearchPlanGraph | Exception:
                try:
                    return ResearchPlanReplanner(root).revise(
                        request=_request(source),
                        candidate_plan=candidate,
                    )
                except ResearchPlanReplanError as error:
                    return error

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = tuple(pool.map(revise, candidates))
            self.assertEqual(
                sum(isinstance(item, ResearchPlanGraph) for item in results),
                1,
            )
            self.assertEqual(
                sum(isinstance(item, ResearchPlanReplanError) for item in results),
                1,
            )
            self.assertEqual(len(store.children(task_id=source.task_id, plan_id=source.plan_id)), 1)

    def test_cli_revise_plan_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = _plan("replan-cli")
            ResearchPlanStore(root).persist(source)
            candidate_path = root / "candidate.json"
            candidate_path.write_text(
                json.dumps(_candidate(source).to_dict()),
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                result = cli_main(
                    [
                        "revise-plan",
                        "--task-id",
                        source.task_id,
                        "--source-plan-id",
                        source.plan_id,
                        "--candidate-plan",
                        str(candidate_path),
                        "--trigger",
                        "USER_CHANGE",
                        "--reason",
                        "The question changed.",
                        "--requested-by",
                        "test-user",
                        "--runs-root",
                        str(root),
                        "--compact",
                    ]
                )
            payload = json.loads(stdout.getvalue())
            self.assertEqual(result, 0)
            self.assertEqual(payload["plan_version"], 2)
            self.assertEqual(payload["parent_plan_id"], source.plan_id)


if __name__ == "__main__":
    unittest.main()
