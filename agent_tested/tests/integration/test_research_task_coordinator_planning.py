from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskControlStore,
    ResearchTaskCoordinator,
)
from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionOrchestrator,
)
from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
from pca_research_agent.planning.focus_orchestration import (
    OpenAIFocusedPlanOrchestrator,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanEntryStore,
)
from pca_research_agent.providers import OpenAIProviderConfig
from tests.fixtures.non_recipe_registry import legacy_registries
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_focused_plan_store import _compilation
from tests.unit.test_openai_research_planning_orchestration import (
    _FiveStageHarness,
)

REQUEST_TEXT = "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
PROVIDER_SHA = "1" * 64
DECIDED_AT = datetime(2026, 8, 12, 12, 0, tzinfo=UTC)


def _bind(
    control: ResearchTaskControlStore,
    *,
    action: ControlAction,
    child_result_type: str,
    child_result_id: str,
    child_artifact: dict[str, Any],
    payload_digit: str,
) -> None:
    with control.transaction("coordinator-planning") as transaction:
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=payload_digit * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=child_artifact,
        )


def _decision() -> dict[str, Any]:
    return {
        "action": "APPROVE_FOCUSED_EXECUTION",
        "researcher_id": "researcher-yue",
        "decision_reason": "Approve only this explicit limited execution slice.",
        "reviewed_all_node_exclusions": True,
        "reviewed_all_capability_class_gaps": True,
        "reviewed_all_dependency_omissions": True,
        "confirms_full_scope_claim_false": True,
        "confirms_omitted_scope_remains_uncompleted": True,
        "approved_experimental_capabilities": [
            "pca.survival.tp53_pfs@0.1.0"
        ],
    }


@pytest.mark.parametrize("contract_version", ["m4a-0.1.0", "m5-0.1.0"])
def test_compile_recovery_preserves_plan_and_respects_completion_contract(
    tmp_path: Path,
    contract_version: str,
) -> None:
    runs_root = tmp_path / "runs"
    task_id = "coordinator-planning"
    _, candidate, receipt, _ = _compilation(
        runs_root,
        task_id=task_id,
        decided_at=DECIDED_AT,
    )
    capability_registry, workflow_registry = synthetic_analysis_registries(
        runs_root
    )
    entry_store = FocusedPlanEntryStore(
        runs_root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        now=lambda: DECIDED_AT,
    )
    entry_store.persist_candidate(candidate)
    review_bundle = entry_store.persist_review(
        candidate=candidate,
        review_receipt=receipt,
    )
    decomposition = TaskDecompositionBundleStore(runs_root).load(
        task_id=task_id,
        decomposition_bundle_id=candidate.source_decomposition_bundle_id,
    )
    control = ResearchTaskControlStore(runs_root, now=lambda: DECIDED_AT)
    control.start_session(
        task_id=task_id,
        raw_request=REQUEST_TEXT,
        coordinator_contract_version=contract_version,
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id=decomposition.decomposition_bundle_id,
        child_artifact=decomposition.artifact_index_artifact,
        payload_digit="2",
    )
    _bind(
        control,
        action=ControlAction.FOCUS_SELECT,
        child_result_type="focused_plan_review_bundle",
        child_result_id=review_bundle.focused_plan_review_receipt_id,
        child_artifact=review_bundle.artifact_index_artifact,
        payload_digit="3",
    )
    real_compilation_store = FocusedPlanCompilationStore(
        runs_root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        now=lambda: DECIDED_AT + timedelta(minutes=1),
    )

    class CrashOnceAfterPersist:
        def __init__(self) -> None:
            self.crashed = False

        def persist(self, result: Any) -> Any:
            bundle = real_compilation_store.persist(result)
            if not self.crashed:
                self.crashed = True
                raise KeyboardInterrupt(
                    "simulated process loss after compilation persistence"
                )
            return bundle

        def load(self, **kwargs: Any) -> Any:
            return real_compilation_store.load(**kwargs)

        def verify_current(self, bundle: Any) -> Any:
            return real_compilation_store.verify_current(bundle)

    crash_store = CrashOnceAfterPersist()
    coordinator = ResearchTaskCoordinator(
        runs_root,
        control_store=control,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        focused_entry_store=entry_store,
        focused_compilation_store=crash_store,
        now=lambda: DECIDED_AT,
    )

    with pytest.raises(KeyboardInterrupt):
        coordinator.advance(
            task_id=task_id,
            expected_control_revision=5,
            action_type="COMPILE_FOCUSED_PLAN",
            researcher_decision=_decision(),
        )
    interrupted = coordinator.inspect(task_id=task_id)
    focused_root = runs_root / task_id / "focused_plans"
    interrupted_compilation_bytes = {
        path.relative_to(focused_root): path.read_bytes()
        for path in focused_root.rglob("*")
        if path.is_file()
    }
    completed = coordinator.advance(
        task_id=task_id,
        expected_control_revision=6,
        action_type="COMPILE_FOCUSED_PLAN",
        researcher_decision=_decision(),
    )
    restarted = ResearchTaskCoordinator(
        runs_root,
        control_store=control,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        focused_entry_store=entry_store,
        focused_compilation_store=real_compilation_store,
    ).inspect(task_id=task_id)

    assert interrupted["status"] == "RECOVERY_REQUIRED"
    assert completed["control_revision"] == 7
    if contract_version == "m4a-0.1.0":
        assert completed["status"] == "BLOCKED"
        assert completed["next_action"] == "NONE"
        assert [item["code"] for item in completed["blockers"]] == [
            "M5_SUCCESSOR_SESSION_REQUIRED"
        ]
        assert all(value is False for value in completed["permissions"].values())
        assert completed["delegated_state"] is None
    else:
        assert completed["status"] == "FOCUSED_DELIVERY_SCOPE_AUTHORING_REQUIRED"
        assert completed["next_action"] == "PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING"
        assert completed["delegated_state"]["status"] == "NOT_STARTED"
        assert completed["delegated_state"]["next_action"] == "PROPOSE_INITIAL_DELIVERY_SCOPE"
        assert completed["blockers"] == []
    assert json.dumps(restarted, sort_keys=True) == json.dumps(completed, sort_keys=True)
    assert interrupted_compilation_bytes == {
        path.relative_to(focused_root): path.read_bytes()
        for path in focused_root.rglob("*")
        if path.is_file()
    }
    binding = control.state(task_id).latest_binding
    assert binding is not None
    compilation = real_compilation_store.load(
        task_id=task_id,
        focused_plan_compilation_id=str(binding.child_result_id),
    )
    assert compilation.result.researcher_decision.decided_at_utc == (
        "2026-08-12T12:00:00+00:00"
    )
    compilation_dirs = [
        path
        for path in (runs_root / task_id / "focused_plans").iterdir()
        if path.is_dir() and path.name.startswith("focused_compilation_")
    ]
    assert len(compilation_dirs) == 1


def test_natural_input_advances_through_five_real_provider_stages_then_stops(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    task_id = "coordinator-five-stage"
    harness = _FiveStageHarness()
    capability_registry, workflow_registry = legacy_registries(runs_root, synthetic=True)

    def decomposition_factory(**kwargs: Any) -> OpenAIDecompositionOrchestrator:
        return OpenAIDecompositionOrchestrator(
            runs_root=kwargs["runs_root"],
            registry_path=kwargs.get("registry_path"),
            intent_client_factory=harness.intent_factory,
            question_graph_client_factory=harness.graph_factory,
            scientific_review_client_factory=harness.decomposition_review_factory,
        )

    def focused_factory(**kwargs: Any) -> OpenAIFocusedPlanOrchestrator:
        return OpenAIFocusedPlanOrchestrator(
            runs_root=kwargs["runs_root"],
            capability_registry=kwargs["capability_registry"],
            workflow_registry=kwargs["workflow_registry"],
            selection_client_factory=harness.focused_selection_factory,
            review_client_factory=harness.focused_review_factory,
        )

    coordinator = ResearchTaskCoordinator(
        runs_root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        decomposition_orchestrator_factory=decomposition_factory,
        focused_orchestrator_factory=focused_factory,
    )
    started = coordinator.start(
        task_id=task_id,
        raw_request=REQUEST_TEXT,
    )
    decomposed = coordinator.advance(
        task_id=task_id,
        expected_control_revision=1,
        action_type="DECOMPOSE",
        provider_config=OpenAIProviderConfig(),
    )
    focused = coordinator.advance(
        task_id=task_id,
        expected_control_revision=3,
        action_type="FOCUS_SELECT",
        provider_config=OpenAIProviderConfig(),
    )
    restarted = ResearchTaskCoordinator(
        runs_root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    ).inspect(task_id=task_id)

    assert started["status"] == "READY_FOR_DECOMPOSITION"
    assert decomposed["status"] == "READY_FOR_FOCUS_SELECTION"
    assert focused["status"] == "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
    assert focused["control_revision"] == 5
    assert restarted == focused
    assert len(harness.decomposition_calls) == 3
    assert len(harness.focused_calls) == 2
    event_log = (runs_root / task_id / "control" / "events.jsonl").read_text(
        encoding="utf-8"
    )
    assert "TP53" not in event_log
    assert "research_question_graph" not in event_log
