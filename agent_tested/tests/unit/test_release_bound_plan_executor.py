from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from pca_research_agent.coordinator.service import (
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.store import ResearchTaskControlStore
from pca_research_agent.planning.executor import (
    AnalysisPlanExecutionError,
    AnalysisPlanExecutor,
)
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
)
from pca_research_agent.planning.store import ResearchPlanStore


class _Workflow:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(dict(kwargs))
        return {
            "task_id": kwargs["task_id"],
            "analysis_id": "analysis_0123456789abcdef",
            "workflow_id": "pca.test.synthetic",
            "workflow_version": "0.1.0",
            "status": "SCIENTIFIC_REVIEW_REQUIRED",
            "plan_context": dict(kwargs["plan_context"]),
        }


class _Registry:
    def __init__(self, workflow: _Workflow) -> None:
        self._workflow = workflow

    def by_capability(self, capability_id: str, version: str) -> Any:
        assert capability_id == "pca.test.synthetic"
        assert version == "0.1.0"
        return SimpleNamespace(factory=lambda: self._workflow)

    def capabilities(self) -> tuple[Any, ...]:
        return (
            SimpleNamespace(
                capability_id="pca.test.synthetic",
                version="0.1.0",
            ),
        )


class _ExecutionStore:
    expected_release: dict[str, Any]
    expected_context: dict[str, Any] | None = None

    def __init__(self, root: Path, **kwargs: Any) -> None:
        self.root = root
        self.kwargs = kwargs

    def start_attempt(self, **kwargs: Any) -> tuple[Any, Any]:
        assert kwargs["execution_release"] == self.expected_release
        assert kwargs["delivery_scope_contract_id"] == ("delivery_scope_contract_0123456789abcdef")
        return (
            SimpleNamespace(
                attempt_id="attempt_0123456789abcdef",
                attempt_number=1,
            ),
            None,
        )

    def record_execution_succeeded(self, **kwargs: Any) -> None:
        type(self).expected_context = dict(kwargs["expected_plan_context"])
        assert kwargs["stage_manifest"]["plan_context"] == self.expected_context


def test_executor_forwards_only_an_explicit_clock_to_every_execution_store(
    tmp_path: Path,
) -> None:
    workflow = _Workflow()
    registry = _Registry(workflow)
    fixed = datetime(2036, 1, 2, 12, 0, tzinfo=UTC)

    def clock() -> datetime:
        return fixed

    explicit = AnalysisPlanExecutor(
        registry,  # type: ignore[arg-type]
        registry,  # type: ignore[arg-type]
        now=clock,
    )._execution_store(tmp_path)
    assert explicit._now is clock
    assert explicit._now() == fixed

    historical_default = AnalysisPlanExecutor(
        registry,  # type: ignore[arg-type]
        registry,  # type: ignore[arg-type]
    )._execution_store(tmp_path)
    assert historical_default._now is not clock
    assert historical_default._now().tzinfo == UTC


def test_executor_rejects_ambiguous_custom_registry_authority() -> None:
    registry = _Registry(_Workflow())

    with pytest.raises(
        AnalysisPlanExecutionError,
        match="requires an explicit capability_registry",
    ):
        AnalysisPlanExecutor(registry)  # type: ignore[arg-type]


def _plan(task_id: str) -> ResearchPlanGraph:
    node = WorkNode(
        work_node_id="work_0123456789abcdef",
        question_node_id="question_1",
        question="Synthetic local analysis",
        capability_class="test_analysis",
        capability_id="pca.test.synthetic",
        capability_version="0.1.0",
        maturity="EXPERIMENTAL",
        execution_mode="LOCAL_PYTHON",
        adapter="tests.SyntheticWorkflow",
        workflow="pca.test.synthetic",
        dependencies=(),
        input_types=("research_question",),
        output_types=("analysis_stage",),
        prerequisites=(),
        validator_ids=("test-validator",),
        guardrail_ids=("test-guardrail",),
        network_required=False,
        approval_status="APPROVED",
        status=WorkNodeStatus.READY,
    )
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
        nodes=(node,),
        edges=(),
        global_stop_conditions=("Stop on failed validation.",),
        coverage_budget=CoverageBudget(1, 1, 1, 1),
        warnings=(),
        can_execute=True,
    )


def _release(task_id: str) -> dict[str, Any]:
    return {
        "execution_release_id": "execution_release_0123456789abcdef",
        "status": "READY_FOR_ROOT_EXECUTION",
        "task_id": task_id,
        "plan_id": "plan_0123456789abcdef",
        "work_node_id": "work_0123456789abcdef",
        "scope_binding": {
            "delivery_scope_contract_id": ("delivery_scope_contract_0123456789abcdef")
        },
        "input_disposition": {"input_disposition_id": "input_disposition_0123456789abcdef"},
    }


def _artifact() -> dict[str, Any]:
    return {
        "artifact_type": "work_node_execution_release",
        "relative_path": (
            "release-bound-task/execution_releases/"
            "execution_release_0123456789abcdef/"
            "work_node_execution_release.json"
        ),
        "sha256": "1" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }


def test_release_bound_executor_passes_exact_attempt_context_v2(
    tmp_path: Path,
) -> None:
    task_id = "release-bound-task"
    control = ResearchTaskControlStore(tmp_path)
    control.start_session(task_id=task_id, raw_request="Synthetic question")
    state = control.state(task_id)
    ResearchPlanStore(tmp_path).persist(_plan(task_id))
    workflow = _Workflow()
    registry = _Registry(workflow)
    release = _release(task_id)
    artifact = _artifact()
    _ExecutionStore.expected_release = release
    _ExecutionStore.expected_context = None

    with (
        patch(
            "pca_research_agent.coordinator.execution.WorkNodeExecutionReleaseStore"
        ) as release_store,
        patch(
            "pca_research_agent.coordinator.execution.WorkNodeExecutionReleaseBuilder"
        ) as release_builder,
        patch(
            "pca_research_agent.planning.executor.PlanExecutionStore",
            _ExecutionStore,
        ),
    ):
        release_store.return_value.load.return_value = (release, artifact)
        release_builder.return_value.build.return_value = release
        manifest = AnalysisPlanExecutor(  # type: ignore[arg-type]
            registry,
            registry,
        ).execute_released(
            runs_root=tmp_path,
            control_state=state,
            execution_release_id=str(release["execution_release_id"]),
            execution_release_artifact=artifact,
        )

    expected = {
        "plan_context_version": "2.0.0",
        "plan_id": "plan_0123456789abcdef",
        "plan_version": "1",
        "work_node_id": "work_0123456789abcdef",
        "question_node_id": "question_1",
        "capability_id": "pca.test.synthetic",
        "capability_version": "0.1.0",
        "attempt_id": "attempt_0123456789abcdef",
        "attempt_number": 1,
        "execution_release_id": "execution_release_0123456789abcdef",
        "execution_release_sha256": "1" * 64,
        "delivery_scope_contract_id": ("delivery_scope_contract_0123456789abcdef"),
        "input_disposition_id": "input_disposition_0123456789abcdef",
    }
    assert manifest["plan_context"] == expected
    assert _ExecutionStore.expected_context == expected
    assert workflow.calls[0]["plan_context"] == expected


def test_release_bound_executor_rejects_current_release_drift(
    tmp_path: Path,
) -> None:
    task_id = "release-bound-task"
    control = ResearchTaskControlStore(tmp_path)
    control.start_session(task_id=task_id, raw_request="Synthetic question")
    state = control.state(task_id)
    ResearchPlanStore(tmp_path).persist(_plan(task_id))
    workflow = _Workflow()
    registry = _Registry(workflow)
    release = _release(task_id)
    artifact = _artifact()

    with (
        patch(
            "pca_research_agent.coordinator.execution.WorkNodeExecutionReleaseStore"
        ) as release_store,
        patch(
            "pca_research_agent.coordinator.execution.WorkNodeExecutionReleaseBuilder"
        ) as release_builder,
    ):
        release_store.return_value.load.return_value = (release, artifact)
        release_builder.return_value.build.return_value = release | {
            "work_node_id": "work_ffffffffffffffff"
        }
        with pytest.raises(
            AnalysisPlanExecutionError,
            match="current verified frontier",
        ):
            AnalysisPlanExecutor(  # type: ignore[arg-type]
                registry,
                registry,
            ).execute_released(
                runs_root=tmp_path,
                control_state=state,
                execution_release_id=str(release["execution_release_id"]),
                execution_release_artifact=artifact,
            )

    assert workflow.calls == []


def test_release_bound_executor_rejects_dependent_preview_before_factory(
    tmp_path: Path,
) -> None:
    task_id = "release-bound-task"
    control = ResearchTaskControlStore(tmp_path)
    control.start_session(task_id=task_id, raw_request="Synthetic question")
    state = control.state(task_id)
    workflow = _Workflow()
    registry = _Registry(workflow)
    release = _release(task_id) | {
        "status": "DEPENDENCY_INPUTS_BOUND",
        "dependent_execution_enabled": False,
    }
    artifact = _artifact()

    with patch(
        "pca_research_agent.coordinator.execution.WorkNodeExecutionReleaseStore"
    ) as release_store:
        release_store.return_value.load.return_value = (release, artifact)
        with pytest.raises(
            AnalysisPlanExecutionError,
            match="not executable",
        ):
            AnalysisPlanExecutor(  # type: ignore[arg-type]
                registry,
                registry,
            ).execute_released(
                runs_root=tmp_path,
                control_state=state,
                execution_release_id=str(release["execution_release_id"]),
                execution_release_artifact=artifact,
            )

    assert workflow.calls == []


def test_interrupted_attempt_stage_inventory_requires_one_exact_v2_match(
    tmp_path: Path,
) -> None:
    task_id = "release-bound-task"
    ResearchPlanStore(tmp_path).persist(_plan(task_id))
    release = _release(task_id)
    expected_context = {
        "plan_context_version": "2.0.0",
        "plan_id": "plan_0123456789abcdef",
        "plan_version": "1",
        "work_node_id": "work_0123456789abcdef",
        "question_node_id": "question_1",
        "capability_id": "pca.test.synthetic",
        "capability_version": "0.1.0",
        "attempt_id": "attempt_0123456789abcdef",
        "attempt_number": 1,
        "execution_release_id": "execution_release_0123456789abcdef",
        "execution_release_sha256": "1" * 64,
        "delivery_scope_contract_id": ("delivery_scope_contract_0123456789abcdef"),
        "input_disposition_id": "input_disposition_0123456789abcdef",
    }
    stage = {
        "task_id": task_id,
        "analysis_id": "analysis_0123456789abcdef",
        "status": "SCIENTIFIC_REVIEW_REQUIRED",
        "plan_context": expected_context,
    }
    stage_path = (
        tmp_path / task_id / "analyses" / "analysis_0123456789abcdef" / "stage_manifest.json"
    )
    stage_path.parent.mkdir(parents=True)
    stage_path.write_text(json.dumps(stage), encoding="utf-8")
    coordinator = ResearchTaskCoordinator.__new__(ResearchTaskCoordinator)
    coordinator._runs_root = tmp_path  # type: ignore[attr-defined]
    intent = SimpleNamespace(
        task_id=task_id,
        plan_id="plan_0123456789abcdef",
        work_node_id="work_0123456789abcdef",
        execution_release_sha256="1" * 64,
    )
    started = SimpleNamespace(
        attempt_id="attempt_0123456789abcdef",
        attempt_number=1,
    )

    found = coordinator._recoverable_attempt_stage(  # type: ignore[arg-type]
        intent=intent,
        release=release,
        started_event=started,
    )

    assert found == stage
    duplicate = (
        tmp_path / task_id / "analyses" / "analysis_ffffffffffffffff" / "stage_manifest.json"
    )
    duplicate.parent.mkdir(parents=True)
    duplicate.write_text(json.dumps(stage), encoding="utf-8")
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="More than one exact stage",
    ):
        coordinator._recoverable_attempt_stage(  # type: ignore[arg-type]
            intent=intent,
            release=release,
            started_event=started,
        )
