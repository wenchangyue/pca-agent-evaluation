from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskControlStore,
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

NOW = datetime(2026, 9, 1, 12, 0, tzinfo=UTC)
TASK_ID = "m5c1-semantic-dispatch"
QUESTION = (
    "In prostate cancer, what does the current literature support about mutual "
    "exclusivity between somatic SPOP mutation and ERG rearrangement, and how should "
    "patient-level association evidence, experimental mechanism evidence, clinical "
    "associations and unresolved hypotheses be distinguished?"
)
EXECUTOR = {
    "model_provider_label": "OpenAI",
    "model_name_label": "gpt-5.6-sol",
    "host_client_label": "Codex",
}


def _sha(value: Any) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            value,
            error_type=AssertionError,
            error_message="Cannot canonicalize semantic dispatch test payload",
        )
    ).hexdigest()


def _result(**changes: Any) -> dict[str, Any]:
    result = {
        "request_kind": "BROAD_RESEARCH",
        "confidence": 0.94,
        "rationale": [
            "The request asks for a structured literature evidence map and inference boundaries."
        ],
        "subject_types": ["gene_alteration_relationship"],
        "suggested_playbook_families": ["pca.open_research_question"],
    }
    result.update(changes)
    return result


def _coordinator(
    root: Path, *, task_id: str = TASK_ID, contract_version: str = "m5-0.2.0"
) -> ResearchTaskCoordinator:
    control = ResearchTaskControlStore(root, now=lambda: NOW)
    coordinator = ResearchTaskCoordinator(
        root,
        control_store=control,
        now=lambda: NOW,
    )
    coordinator.start(
        task_id=task_id,
        raw_request=QUESTION,
        coordinator_contract_version=contract_version,
    )
    return coordinator


def _stage(prepared: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    request = prepared["model_action_request"]
    return [
        {
            "stage_name": "SemanticDispatchClassification",
            "host_tool_name": "operator_attested_structured_classification",
            "host_bridge_contract_version": "m5-0.2.0",
            "source_payload_sha256": request["context_payload_sha256"],
            "predecessor_result_sha256": None,
            "structured_result_sha256": _sha(result),
            **EXECUTOR,
            "host_session_label_sha256": "8" * 64,
            "identity_assurance": "SELF_ASSERTED_HOST",
            "independence_assurance": "NOT_APPLICABLE",
            "runtime_verifiable_model_identity": False,
            "usage_disposition": "UNAVAILABLE",
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
        }
    ]


@pytest.mark.parametrize("contract_version", ["m5-0.2.0", "m5-0.3.0"])
def test_exact_question_classifies_then_projects_decompose(
    tmp_path: Path, contract_version
) -> None:
    coordinator = _coordinator(tmp_path, contract_version=contract_version)
    initial = coordinator.inspect(task_id=TASK_ID)
    assert initial["status"] == "READY_FOR_SEMANTIC_CLASSIFICATION"
    assert initial["next_action"] == ControlAction.CLASSIFY_REQUEST.value
    assert initial["permissions"]["control_classify_request"] is True

    prepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=initial["control_revision"],
        action_type=ControlAction.CLASSIFY_REQUEST,
        executor_assertion=EXECUTOR,
    )
    assert prepared["schema_version"] == "0.8.0"
    assert prepared["model_action_request"]["no_network"] is True
    assert prepared["model_action_request"]["semantic_classification_attempt_limit"] == 1
    pending = coordinator.inspect(task_id=TASK_ID)
    assert pending["status"] == "SEMANTIC_CLASSIFICATION_RESULT_REQUIRED"
    assert pending["permissions"]["control_adopt_dispatch_classification"] is True

    result = _result()
    adopted = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=pending["control_revision"],
        action_type=ControlAction.CLASSIFY_REQUEST,
        action_key_sha256=prepared["action_key_sha256"],
        child_result_id="",
        structured_result=result,
        stage_receipts=_stage(prepared, result),
    )
    assert adopted["status"] == "READY_FOR_DECOMPOSITION"
    assert adopted["next_action"] == ControlAction.DECOMPOSE.value
    assert adopted["permissions"]["control_advance_decompose"] is True

    replay = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=adopted["control_revision"],
        action_type=ControlAction.CLASSIFY_REQUEST,
        action_key_sha256=prepared["action_key_sha256"],
        child_result_id="",
        structured_result=result,
        stage_receipts=_stage(prepared, result),
    )
    assert replay == adopted

    decomposition = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=adopted["control_revision"],
        action_type=ControlAction.DECOMPOSE,
        executor_assertion=EXECUTOR,
    )
    predecessor = decomposition["model_action_request"]["action_predecessor_artifact"]
    assert predecessor is not None
    assert predecessor["artifact_type"] == "semantic_dispatch_artifact_index"
    assert (
        decomposition["context_packet"]["semantic_dispatch_classification_artifact"] == predecessor
    )


def test_malformed_result_closes_the_only_attempt(tmp_path: Path) -> None:
    coordinator = _coordinator(tmp_path)
    initial = coordinator.inspect(task_id=TASK_ID)
    prepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=initial["control_revision"],
        action_type=ControlAction.CLASSIFY_REQUEST,
        executor_assertion=EXECUTOR,
    )
    malformed = _result(answer="not allowed")
    blocked = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.CLASSIFY_REQUEST,
        action_key_sha256=prepared["action_key_sha256"],
        child_result_id="",
        structured_result=malformed,
        stage_receipts=_stage(prepared, malformed),
    )
    assert blocked["status"] == "BLOCKED"
    assert blocked["permissions"]["control_adopt_dispatch_classification"] is False
    assert blocked["permissions"]["control_advance_decompose"] is False
    with pytest.raises(ResearchTaskCoordinatorActionError):
        coordinator.adopt_research_task_model_action_result(
            task_id=TASK_ID,
            expected_control_revision=blocked["control_revision"],
            action_type=ControlAction.CLASSIFY_REQUEST,
            action_key_sha256=prepared["action_key_sha256"],
            child_result_id="",
            structured_result=_result(),
            stage_receipts=_stage(prepared, _result()),
        )
    current = coordinator.inspect(task_id=TASK_ID)
    assert current == blocked


def test_invalid_host_receipt_consumes_the_only_attempt(tmp_path: Path) -> None:
    coordinator = _coordinator(tmp_path)
    initial = coordinator.inspect(task_id=TASK_ID)
    prepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=initial["control_revision"],
        action_type=ControlAction.CLASSIFY_REQUEST,
        executor_assertion=EXECUTOR,
    )
    result = _result()
    receipts = _stage(prepared, result)
    receipts[0]["source_payload_sha256"] = "9" * 64
    blocked = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.CLASSIFY_REQUEST,
        action_key_sha256=prepared["action_key_sha256"],
        child_result_id="",
        structured_result=result,
        stage_receipts=receipts,
    )
    assert blocked["status"] == "BLOCKED"
    assert blocked["blockers"][0]["code"] == "HOST_RECEIPT_INVALID"
    with pytest.raises(ResearchTaskCoordinatorActionError):
        coordinator.prepare_research_task_model_action(
            task_id=TASK_ID,
            expected_control_revision=blocked["control_revision"],
            action_type=ControlAction.CLASSIFY_REQUEST,
            executor_assertion=EXECUTOR,
        )


def test_historical_m5_contract_keeps_old_abstention(tmp_path: Path) -> None:
    control = ResearchTaskControlStore(tmp_path, now=lambda: NOW)
    coordinator = ResearchTaskCoordinator(tmp_path, control_store=control, now=lambda: NOW)
    snapshot = coordinator.start(
        task_id="historical",
        raw_request=QUESTION,
        coordinator_contract_version="m5-0.1.0",
    )
    assert snapshot["status"] == "NEEDS_MODEL_CLASSIFICATION"
    assert snapshot["permissions"]["control_classify_request"] is False


def test_explicit_rule_route_skips_classification(tmp_path: Path) -> None:
    control = ResearchTaskControlStore(tmp_path, now=lambda: NOW)
    coordinator = ResearchTaskCoordinator(tmp_path, control_store=control, now=lambda: NOW)
    snapshot = coordinator.start(
        task_id="explicit",
        raw_request="全面评价神经内分泌前列腺癌的研究前沿",
        coordinator_contract_version="m5-0.2.0",
    )
    assert snapshot["status"] == "READY_FOR_DECOMPOSITION"
    assert snapshot["next_action"] == ControlAction.DECOMPOSE.value
