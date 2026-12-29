from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jsonschema

from pca_research_agent.analysis.review import (
    REVIEW_DIMENSIONS,
    AnalysisReviewService,
)
from pca_research_agent.cli import main as cli_main
from pca_research_agent.planning.executor import (
    AnalysisPlanExecutionError,
    AnalysisPlanExecutor,
)
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanEdge,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
    work_node_sha256,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeEvent,
    WorkNodeEventType,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.store import ResearchPlanStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ID = "work_1111111111111111"
DOWNSTREAM_ID = "work_2222222222222222"


def _work_node(
    *,
    work_node_id: str,
    capability_id: str,
    dependencies: tuple[str, ...] = (),
) -> WorkNode:
    return WorkNode(
        work_node_id=work_node_id,
        question_node_id=f"question_{work_node_id[-4:]}",
        question=f"Run {capability_id}.",
        capability_class="test_analysis",
        capability_id=capability_id,
        capability_version="0.1.0",
        maturity="EXPERIMENTAL",
        execution_mode="LOCAL",
        adapter=f"tests.{capability_id}",
        workflow=capability_id,
        dependencies=dependencies,
        input_types=("research_question",),
        output_types=("analysis_stage",),
        prerequisites=(),
        validator_ids=("test-validator",),
        guardrail_ids=("test-guardrail",),
        network_required=False,
        approval_status="APPROVED",
        status=WorkNodeStatus.READY,
    )


def _plan(task_id: str, *, two_nodes: bool = True) -> ResearchPlanGraph:
    upstream = _work_node(
        work_node_id=UPSTREAM_ID,
        capability_id="pca.test.upstream",
    )
    nodes = (upstream,)
    edges: tuple[PlanEdge, ...] = ()
    if two_nodes:
        downstream = _work_node(
            work_node_id=DOWNSTREAM_ID,
            capability_id="pca.test.downstream",
            dependencies=(UPSTREAM_ID,),
        )
        nodes = (upstream, downstream)
        edges = (PlanEdge(source=UPSTREAM_ID, target=DOWNSTREAM_ID),)
    return ResearchPlanGraph(
        schema_version="1.0.0",
        task_id=task_id,
        plan_id="plan_0123456789abcdef",
        plan_version=1,
        graph_id="graph_test",
        review_id="review_test",
        retrieval_id="retrieval_test",
        registry_version="test",
        status=PlanStatus.READY,
        next_stage="EXECUTION",
        nodes=nodes,
        edges=edges,
        global_stop_conditions=("Stop on failed validation.",),
        coverage_budget=CoverageBudget(
            question_node_count=len(nodes),
            covered_question_node_count=len(nodes),
            requested_capability_class_count=len(nodes),
            covered_capability_class_count=len(nodes),
        ),
        warnings=(),
        can_execute=True,
    )


class _WorkflowFactory:
    def __init__(self, capability_id: str, outcomes: list[Exception | None]) -> None:
        self.capability_id = capability_id
        self.outcomes = outcomes
        self.run_count = 0

    def __call__(self) -> _FakeWorkflow:
        return _FakeWorkflow(self)


class _FakeWorkflow:
    def __init__(self, owner: _WorkflowFactory) -> None:
        self._owner = owner

    def run(
        self,
        *,
        task_id: str,
        runs_root: Path,
        plan_context: dict[str, str],
    ) -> dict[str, Any]:
        index = self._owner.run_count
        self._owner.run_count += 1
        outcome = self._owner.outcomes[index] if index < len(self._owner.outcomes) else None
        if outcome is not None:
            raise outcome
        digest = hashlib.sha256(
            f"{task_id}|{self._owner.capability_id}|{index}".encode()
        ).hexdigest()[:16]
        analysis_id = f"analysis_{digest}"
        bundle = runs_root / task_id / "analyses" / analysis_id
        data_path = bundle / "inputs" / "fixture.csv"
        data_path.parent.mkdir(parents=True)
        data_content = b"sample_id,value\nS1,1\n"
        data_path.write_bytes(data_content)
        os.chmod(data_path, 0o600)
        stage = {
            "task_id": task_id,
            "analysis_id": analysis_id,
            "workflow_id": self._owner.capability_id,
            "workflow_version": "0.1.0",
            "status": "SCIENTIFIC_REVIEW_REQUIRED",
            "plan_context": plan_context,
            "artifacts": [
                {
                    "artifact_type": "test_fixture",
                    "relative_path": data_path.relative_to(runs_root).as_posix(),
                    "sha256": hashlib.sha256(data_content).hexdigest(),
                    "byte_size": len(data_content),
                    "media_type": "text/csv",
                }
            ],
        }
        stage_path = bundle / "stage_manifest.json"
        stage_path.write_text(
            json.dumps(stage, ensure_ascii=False),
            encoding="utf-8",
        )
        os.chmod(stage_path, 0o600)
        return stage


class _FakeRegistry:
    def __init__(self, factories: dict[str, _WorkflowFactory]) -> None:
        self._factories = factories

    def by_capability(self, capability_id: str, capability_version: str) -> Any:
        if capability_version != "0.1.0" or capability_id not in self._factories:
            raise ValueError("Unregistered fake capability")
        return SimpleNamespace(
            workflow_id=capability_id,
            workflow_version=capability_version,
            factory=self._factories[capability_id],
        )

    def capabilities(self) -> tuple[Any, ...]:
        return tuple(
            SimpleNamespace(
                capability_id=capability_id,
                version="0.1.0",
                capability_class="test_analysis",
                network_required=False,
                resource_ids=("pca.test_fixture.synthetic_local_data",),
            )
            for capability_id in self._factories
        )


class _FactoryFailureRegistry:
    def by_capability(self, capability_id: str, capability_version: str) -> Any:
        def fail_factory() -> None:
            raise RuntimeError("synthetic factory failure")

        return SimpleNamespace(
            workflow_id=capability_id,
            workflow_version=capability_version,
            factory=fail_factory,
        )

    @staticmethod
    def capabilities() -> tuple[Any, ...]:
        return (
            SimpleNamespace(
                capability_id="pca.test.upstream",
                version="0.1.0",
                capability_class="test_analysis",
                network_required=False,
                resource_ids=("pca.test_fixture.synthetic_local_data",),
            ),
        )


def _review_payload(
    *,
    task_id: str,
    analysis_id: str,
    stage_sha256: str,
    recommendation: str = "APPROVE",
) -> dict[str, Any]:
    failing = recommendation != "APPROVE"
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "stage_manifest_sha256": stage_sha256,
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6-sol",
            "host": "CODEX_HOST",
            "prompt_version": "analysis-review-v1",
            "role": "SCIENTIFIC_REVIEWER",
        },
        "recommendation": recommendation,
        "dimensions": [
            {
                "dimension": dimension,
                "verdict": "FAIL" if failing and index == 0 else "PASS",
                "rationale": f"{dimension} was checked.",
            }
            for index, dimension in enumerate(REVIEW_DIMENSIONS)
        ],
        "critical_issues": ["The analysis requires revision."] if failing else [],
        "warnings": ["Synthetic test fixture."],
        "approved_interpretation": "The fixture analysis completed.",
        "claim_boundary": "This synthetic fixture supports no scientific claim.",
        "limitations": ["Synthetic data."],
        "summary": "The analysis review was completed.",
    }


def _finalize(
    *,
    root: Path,
    task_id: str,
    analysis_id: str,
    recommendation: str = "APPROVE",
) -> None:
    stage_path = root / task_id / "analyses" / analysis_id / "stage_manifest.json"
    stage_sha256 = hashlib.sha256(stage_path.read_bytes()).hexdigest()
    AnalysisReviewService().finalize(
        runs_root=root,
        task_id=task_id,
        analysis_id=analysis_id,
        review_payload=_review_payload(
            task_id=task_id,
            analysis_id=analysis_id,
            stage_sha256=stage_sha256,
            recommendation=recommendation,
        ),
    )


def _write_review_input(
    *,
    root: Path,
    stage: dict[str, Any],
) -> Path:
    stage_path = (
        root
        / str(stage["task_id"])
        / "analyses"
        / str(stage["analysis_id"])
        / "stage_manifest.json"
    )
    review_path = root / f"{stage['analysis_id']}_review.json"
    review_path.write_text(
        json.dumps(
            _review_payload(
                task_id=str(stage["task_id"]),
                analysis_id=str(stage["analysis_id"]),
                stage_sha256=hashlib.sha256(stage_path.read_bytes()).hexdigest(),
            )
        ),
        encoding="utf-8",
    )
    return review_path


class PlanExecutionRuntimeTests(unittest.TestCase):
    def test_unknown_work_node_event_type_is_wrapped(self) -> None:
        payload = {
            "schema_version": "1.0.0",
            "event_id": "plan_event_0123456789abcdef",
            "task_id": "event-type-test",
            "plan_id": "plan_0123456789abcdef",
            "plan_version": 1,
            "work_node_id": "work_0123456789abcdef",
            "sequence": 1,
            "event_type": "UNKNOWN_EVENT_TYPE",
            "attempt_id": "attempt_0123456789abcdef",
            "attempt_number": 1,
            "max_attempts": 3,
            "idempotency_key": "unknown-event-test",
            "artifact": None,
            "error_code": None,
            "error_message": None,
            "previous_event_id": None,
            "occurred_at_utc": "2026-08-13T12:00:00+00:00",
        }
        with self.assertRaises(PlanExecutionError):
            WorkNodeEvent.from_dict(payload)

    def test_execution_release_is_rechecked_inside_attempt_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-release-lock", two_nodes=False)
            plan_store = ResearchPlanStore(root)
            plan_store.persist(plan)
            release = {
                "status": "READY_FOR_ROOT_EXECUTION",
                "task_id": plan.task_id,
                "plan_id": plan.plan_id,
                "plan_version": plan.plan_version,
                "plan_artifact": plan_store.artifact_reference(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                ),
                "work_node_id": UPSTREAM_ID,
                "work_node_sha256": work_node_sha256(
                    plan.nodes[0],
                    plan_schema_version=plan.schema_version,
                ),
                "execution_event_count": 0,
                "execution_event_head_id": None,
                "execution_event_head_sha256": None,
                "attempt_number_to_claim": 1,
                "scope_binding": None,
                "dependency_completion_artifacts": [],
                "input_disposition": {"status": "ROOT_EXTERNAL_INPUTS"},
            }
            runtime = PlanExecutionStore(root)

            with self.assertRaisesRegex(
                PlanExecutionError,
                "exact locked start state",
            ):
                runtime.start_attempt(
                    plan=plan,
                    work_node_id=UPSTREAM_ID,
                    execution_release=release | {"attempt_number_to_claim": 2},
                )
            self.assertEqual(
                runtime.state(task_id=plan.task_id, plan_id=plan.plan_id).event_count,
                0,
            )

            started, _ = runtime.start_attempt(
                plan=plan,
                work_node_id=UPSTREAM_ID,
                execution_release=release,
            )
            self.assertEqual(started.attempt_number, 1)
            with self.assertRaisesRegex(
                PlanExecutionError,
                "exact locked start state",
            ):
                runtime.start_attempt(
                    plan=plan,
                    work_node_id=UPSTREAM_ID,
                    execution_release=release,
                )

    def test_persisted_public_data_plan_is_blocked_before_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = _plan("plan-runtime-public-data-block", two_nodes=False)
            public_node = replace(
                base.nodes[0],
                capability_class="survival_analysis",
                capability_id="pca.survival.tp53_pfs",
                capability_version="0.1.0",
                adapter=("pca_research_agent.analysis.tp53_pfs.Tp53PfsSurvivalWorkflow"),
                workflow="workflows/tp53_pfs_survival_v1",
                network_required=True,
            )
            plan = replace(base, nodes=(public_node,))
            ResearchPlanStore(root).persist(plan)

            with self.assertRaisesRegex(
                AnalysisPlanExecutionError,
                "DatasetPassport",
            ):
                AnalysisPlanExecutor().execute(
                    runs_root=root,
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                    work_node_id=public_node.work_node_id,
                )

            self.assertEqual(
                PlanExecutionStore(root)
                .state(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )
                .event_count,
                0,
            )
            self.assertFalse((root / plan.task_id / "analyses").exists())

    def test_run_plan_cli_reports_public_data_block_without_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = _plan("plan-cli-public-data-block", two_nodes=False)
            public_node = replace(
                base.nodes[0],
                capability_class="survival_analysis",
                capability_id="pca.survival.tp53_pfs",
                capability_version="0.1.0",
                adapter=("pca_research_agent.analysis.tp53_pfs.Tp53PfsSurvivalWorkflow"),
                workflow="workflows/tp53_pfs_survival_v1",
                network_required=True,
            )
            plan = replace(base, nodes=(public_node,))
            ResearchPlanStore(root).persist(plan)

            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = cli_main(
                    (
                        "run-plan",
                        "--runs-root",
                        str(root),
                        "--task-id",
                        plan.task_id,
                        "--plan-id",
                        plan.plan_id,
                        "--work-node-id",
                        public_node.work_node_id,
                        "--compact",
                    )
                )

            self.assertEqual(exit_code, 1)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("Plan execution blocked", stderr.getvalue())
            self.assertIn("DatasetPassport", stderr.getvalue())
            self.assertEqual(
                PlanExecutionStore(root)
                .state(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )
                .event_count,
                0,
            )
            self.assertFalse((root / plan.task_id / "analyses").exists())

    def test_injected_runtime_clock_is_deterministic_and_requires_utc(self) -> None:
        fixed_now = datetime(2030, 1, 2, 3, 4, 5, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-clock", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            event, _ = PlanExecutionStore(
                root,
                now=lambda: fixed_now,
            ).start_attempt(plan=plan, work_node_id=UPSTREAM_ID)
            self.assertEqual(event.occurred_at_utc, fixed_now.isoformat())

        invalid_clocks = (
            (lambda: fixed_now.replace(tzinfo=None), "aware UTC"),
            (
                lambda: datetime(
                    2030,
                    1,
                    2,
                    3,
                    4,
                    5,
                    tzinfo=timezone(timedelta(hours=1)),
                ),
                "return UTC",
            ),
        )
        for index, (clock, message) in enumerate(invalid_clocks):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plan = _plan(f"plan-runtime-invalid-clock-{index}", two_nodes=False)
                ResearchPlanStore(root).persist(plan)
                with self.assertRaisesRegex(PlanExecutionError, message):
                    PlanExecutionStore(root, now=clock).start_attempt(
                        plan=plan,
                        work_node_id=UPSTREAM_ID,
                    )

    def test_approved_completion_releases_dependent_work_node(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-release")
            ResearchPlanStore(root).persist(plan)
            registry = _FakeRegistry(
                {
                    "pca.test.upstream": _WorkflowFactory(
                        "pca.test.upstream",
                        [None],
                    ),
                    "pca.test.downstream": _WorkflowFactory(
                        "pca.test.downstream",
                        [None],
                    ),
                }
            )
            executor = AnalysisPlanExecutor(registry, registry)  # type: ignore[arg-type]

            initial = executor.state(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            self.assertEqual(initial.node(UPSTREAM_ID).status, WorkNodeRuntimeStatus.READY)
            self.assertEqual(
                initial.node(DOWNSTREAM_ID).status,
                WorkNodeRuntimeStatus.WAITING_DEPENDENCIES,
            )
            with self.assertRaisesRegex(
                AnalysisPlanExecutionError,
                "WAITING_DEPENDENCIES",
            ):
                executor.execute(
                    runs_root=root,
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                    work_node_id=DOWNSTREAM_ID,
                )

            upstream_stage = executor.execute(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                work_node_id=UPSTREAM_ID,
            )
            before_review = executor.state(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            self.assertEqual(
                before_review.node(UPSTREAM_ID).status,
                WorkNodeRuntimeStatus.REVIEW_REQUIRED,
            )
            self.assertEqual(
                before_review.node(DOWNSTREAM_ID).status,
                WorkNodeRuntimeStatus.WAITING_DEPENDENCIES,
            )

            _finalize(
                root=root,
                task_id=plan.task_id,
                analysis_id=upstream_stage["analysis_id"],
            )
            completed = executor.reconcile_analysis_review(
                runs_root=root,
                task_id=plan.task_id,
                analysis_id=upstream_stage["analysis_id"],
            )
            self.assertEqual(completed.status, WorkNodeRuntimeStatus.COMPLETED)
            event_count_before_resync = (
                PlanExecutionStore(root)
                .state(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )
                .event_count
            )
            repeated = executor.reconcile_analysis_review(
                runs_root=root,
                task_id=plan.task_id,
                analysis_id=upstream_stage["analysis_id"],
            )
            event_count_after_resync = (
                PlanExecutionStore(root)
                .state(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )
                .event_count
            )
            self.assertEqual(repeated.status, WorkNodeRuntimeStatus.COMPLETED)
            self.assertEqual(event_count_before_resync, event_count_after_resync)
            released = executor.state(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            self.assertEqual(
                released.node(DOWNSTREAM_ID).status,
                WorkNodeRuntimeStatus.READY,
            )

            completion_path = (
                root
                / plan.task_id
                / "plans"
                / plan.plan_id
                / "execution"
                / "completions"
                / UPSTREAM_ID
                / "work_node_completion.json"
            )
            completion_schema = json.loads(
                (PROJECT_ROOT / "schemas" / "work_node_completion.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            jsonschema.validate(
                json.loads(completion_path.read_text(encoding="utf-8")),
                completion_schema,
            )

            downstream_stage = executor.execute(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                work_node_id=DOWNSTREAM_ID,
            )
            _finalize(
                root=root,
                task_id=plan.task_id,
                analysis_id=downstream_stage["analysis_id"],
            )
            executor.reconcile_analysis_review(
                runs_root=root,
                task_id=plan.task_id,
                analysis_id=downstream_stage["analysis_id"],
            )
            terminal = executor.state(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            self.assertEqual(terminal.status.value, "COMPLETED")

            event_schema = json.loads(
                (PROJECT_ROOT / "schemas" / "work_node_event.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            events = PlanExecutionStore(root).events(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            self.assertEqual(len(events), 6)
            for event in events:
                jsonschema.validate(event.to_dict(), event_schema)

    def test_failed_attempt_is_recorded_and_can_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-retry", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            factory = _WorkflowFactory(
                "pca.test.upstream",
                [RuntimeError("synthetic first-attempt failure"), None],
            )
            registry = _FakeRegistry({"pca.test.upstream": factory})
            executor = AnalysisPlanExecutor(registry, registry)  # type: ignore[arg-type]

            with self.assertRaisesRegex(
                AnalysisPlanExecutionError,
                "synthetic first-attempt failure",
            ):
                executor.execute(
                    runs_root=root,
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                    work_node_id=UPSTREAM_ID,
                )
            failed = executor.state(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            ).node(UPSTREAM_ID)
            self.assertEqual(failed.status, WorkNodeRuntimeStatus.FAILED_RETRYABLE)
            self.assertEqual(failed.attempt_count, 1)
            events = PlanExecutionStore(root).events(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            self.assertEqual(
                [event.event_type for event in events],
                [
                    WorkNodeEventType.EXECUTION_STARTED,
                    WorkNodeEventType.EXECUTION_FAILED,
                ],
            )
            self.assertEqual(events[-1].error_code, "RuntimeError")

            executor.execute(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                work_node_id=UPSTREAM_ID,
            )
            retried = executor.state(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            ).node(UPSTREAM_ID)
            self.assertEqual(retried.status, WorkNodeRuntimeStatus.REVIEW_REQUIRED)
            self.assertEqual(retried.attempt_count, 2)

    def test_workflow_factory_failure_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-factory-failure", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            registry = _FactoryFailureRegistry()
            executor = AnalysisPlanExecutor(registry, registry)  # type: ignore[arg-type]
            with self.assertRaisesRegex(
                AnalysisPlanExecutionError,
                "synthetic factory failure",
            ):
                executor.execute(
                    runs_root=root,
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                    work_node_id=UPSTREAM_ID,
                )
            state = executor.state(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            ).node(UPSTREAM_ID)
            self.assertEqual(state.status, WorkNodeRuntimeStatus.FAILED_RETRYABLE)
            self.assertTrue(state.can_execute)

    def test_in_memory_plan_mismatch_cannot_append_an_event(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-memory-mismatch", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            changed = replace(plan, registry_version="tampered-in-memory")
            store = PlanExecutionStore(root)
            with self.assertRaisesRegex(
                PlanExecutionError,
                "differs from its immutable Artifact",
            ):
                store.start_attempt(plan=changed, work_node_id=UPSTREAM_ID)
            self.assertEqual(
                store.state(task_id=plan.task_id, plan_id=plan.plan_id).event_count,
                0,
            )

    def test_interrupted_running_attempt_requires_explicit_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-interrupted", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            store = PlanExecutionStore(root)
            started, running = store.start_attempt(
                plan=plan,
                work_node_id=UPSTREAM_ID,
            )
            self.assertEqual(running.status, WorkNodeRuntimeStatus.RUNNING)
            with self.assertRaisesRegex(PlanExecutionError, "RUNNING"):
                store.start_attempt(plan=plan, work_node_id=UPSTREAM_ID)

            recovered = store.recover_interrupted_attempt(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                work_node_id=UPSTREAM_ID,
                reason="The worker process exited before producing a stage manifest.",
            )
            self.assertEqual(recovered.status, WorkNodeRuntimeStatus.FAILED_RETRYABLE)
            second, running_again = store.start_attempt(
                plan=plan,
                work_node_id=UPSTREAM_ID,
            )
            self.assertNotEqual(second.attempt_id, started.attempt_id)
            self.assertEqual(second.attempt_number, 2)
            self.assertEqual(running_again.status, WorkNodeRuntimeStatus.RUNNING)

    def test_retry_exhaustion_blocks_node_and_its_dependents(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-exhausted")
            ResearchPlanStore(root).persist(plan)
            store = PlanExecutionStore(root)
            for attempt_number in range(1, 4):
                started, _ = store.start_attempt(
                    plan=plan,
                    work_node_id=UPSTREAM_ID,
                )
                _, failed = store.record_execution_failed(
                    plan=plan,
                    work_node_id=UPSTREAM_ID,
                    attempt_id=started.attempt_id,
                    error_code="SYNTHETIC_FAILURE",
                    error_message=f"Synthetic attempt {attempt_number} failed.",
                )
            self.assertEqual(failed.status, WorkNodeRuntimeStatus.BLOCKED)
            terminal = store.state(task_id=plan.task_id, plan_id=plan.plan_id)
            self.assertEqual(
                terminal.node(DOWNSTREAM_ID).status,
                WorkNodeRuntimeStatus.BLOCKED_BY_DEPENDENCY,
            )
            self.assertEqual(terminal.status.value, "BLOCKED")
            with self.assertRaisesRegex(PlanExecutionError, "BLOCKED"):
                store.start_attempt(plan=plan, work_node_id=UPSTREAM_ID)

    def test_completion_tampering_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-runtime-tamper", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            registry = _FakeRegistry(
                {
                    "pca.test.upstream": _WorkflowFactory(
                        "pca.test.upstream",
                        [None],
                    )
                }
            )
            executor = AnalysisPlanExecutor(registry, registry)  # type: ignore[arg-type]
            stage = executor.execute(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                work_node_id=UPSTREAM_ID,
            )
            _finalize(
                root=root,
                task_id=plan.task_id,
                analysis_id=stage["analysis_id"],
            )
            executor.reconcile_analysis_review(
                runs_root=root,
                task_id=plan.task_id,
                analysis_id=stage["analysis_id"],
            )
            completion_path = (
                root
                / plan.task_id
                / "plans"
                / plan.plan_id
                / "execution"
                / "completions"
                / UPSTREAM_ID
                / "work_node_completion.json"
            )
            completion_path.write_text(
                completion_path.read_text(encoding="utf-8").replace(
                    '"outcome":"APPROVED"',
                    '"outcome":"TAMPERED"',
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                PlanExecutionError,
                "Artifact (size|hash) changed",
            ):
                PlanExecutionStore(root).state(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )


class PlanExecutionCliTests(unittest.TestCase):
    def test_plan_state_and_interrupted_recovery_commands(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-cli-state-recovery", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=UPSTREAM_ID,
            )

            state_output = io.StringIO()
            with redirect_stdout(state_output):
                exit_code = cli_main(
                    (
                        "plan-state",
                        "--runs-root",
                        str(root),
                        "--task-id",
                        plan.task_id,
                        "--plan-id",
                        plan.plan_id,
                        "--compact",
                    )
                )
            self.assertEqual(exit_code, 0)
            self.assertEqual(
                json.loads(state_output.getvalue())["nodes"][0]["status"],
                "RUNNING",
            )

            recovery_output = io.StringIO()
            with redirect_stdout(recovery_output):
                exit_code = cli_main(
                    (
                        "recover-plan-attempt",
                        "--runs-root",
                        str(root),
                        "--task-id",
                        plan.task_id,
                        "--plan-id",
                        plan.plan_id,
                        "--work-node-id",
                        UPSTREAM_ID,
                        "--reason",
                        "Synthetic worker interruption.",
                        "--compact",
                    )
                )
            self.assertEqual(exit_code, 0)
            self.assertEqual(
                json.loads(recovery_output.getvalue())["status"],
                "FAILED_RETRYABLE",
            )

    def test_sync_plan_review_command_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-cli-sync-review", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            registry = _FakeRegistry(
                {
                    "pca.test.upstream": _WorkflowFactory(
                        "pca.test.upstream",
                        [None],
                    )
                }
            )
            executor = AnalysisPlanExecutor(registry, registry)  # type: ignore[arg-type]
            stage = executor.execute(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                work_node_id=UPSTREAM_ID,
            )
            _finalize(
                root=root,
                task_id=plan.task_id,
                analysis_id=stage["analysis_id"],
            )
            event_count_before = (
                PlanExecutionStore(root)
                .state(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )
                .event_count
            )

            outputs: list[dict[str, Any]] = []
            for _ in range(2):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    exit_code = cli_main(
                        (
                            "sync-plan-review",
                            "--runs-root",
                            str(root),
                            "--task-id",
                            plan.task_id,
                            "--analysis-id",
                            str(stage["analysis_id"]),
                            "--compact",
                        )
                    )
                self.assertEqual(exit_code, 0)
                outputs.append(json.loads(stdout.getvalue()))
            event_count_after = (
                PlanExecutionStore(root)
                .state(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )
                .event_count
            )
            self.assertEqual(outputs[0]["status"], "COMPLETED")
            self.assertEqual(outputs[1]["status"], "COMPLETED")
            self.assertEqual(event_count_before + 1, event_count_after)

    def test_finalize_review_automatically_syncs_planned_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = _plan("plan-cli-auto-sync", two_nodes=False)
            ResearchPlanStore(root).persist(plan)
            registry = _FakeRegistry(
                {
                    "pca.test.upstream": _WorkflowFactory(
                        "pca.test.upstream",
                        [None],
                    )
                }
            )
            executor = AnalysisPlanExecutor(registry, registry)  # type: ignore[arg-type]
            stage = executor.execute(
                runs_root=root,
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                work_node_id=UPSTREAM_ID,
            )
            review_path = _write_review_input(root=root, stage=stage)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = cli_main(
                    (
                        "finalize-analysis-review",
                        "--runs-root",
                        str(root),
                        "--task-id",
                        plan.task_id,
                        "--analysis-id",
                        str(stage["analysis_id"]),
                        "--review-file",
                        str(review_path),
                        "--compact",
                    )
                )
            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "APPROVED")
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(
                PlanExecutionStore(root)
                .state(task_id=plan.task_id, plan_id=plan.plan_id)
                .node(UPSTREAM_ID)
                .status,
                WorkNodeRuntimeStatus.COMPLETED,
            )

    def test_finalize_review_preserves_success_when_auto_sync_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id = "plan-cli-sync-failure"
            stage = _WorkflowFactory(
                "pca.test.upstream",
                [None],
            )().run(
                task_id=task_id,
                runs_root=root,
                plan_context={
                    "plan_id": "plan_ffffffffffffffff",
                    "plan_version": "1",
                    "work_node_id": UPSTREAM_ID,
                    "question_node_id": "question_1111",
                    "capability_id": "pca.test.upstream",
                    "capability_version": "0.1.0",
                },
            )
            review_path = _write_review_input(root=root, stage=stage)
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exit_code = cli_main(
                    (
                        "finalize-analysis-review",
                        "--runs-root",
                        str(root),
                        "--task-id",
                        task_id,
                        "--analysis-id",
                        str(stage["analysis_id"]),
                        "--review-file",
                        str(review_path),
                        "--compact",
                    )
                )
            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["status"], "APPROVED")
            self.assertIn("sync-plan-review", stderr.getvalue())
            self.assertTrue(
                (
                    root / task_id / "analyses" / str(stage["analysis_id"]) / "final_manifest.json"
                ).is_file()
            )


if __name__ == "__main__":
    unittest.main()
