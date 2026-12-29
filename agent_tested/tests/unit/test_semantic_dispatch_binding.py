from __future__ import annotations

import hashlib

import pytest

from pca_research_agent.dispatcher.binding import (
    SemanticDispatchBindingError,
    SemanticDispatchClassificationStore,
    semantic_dispatcher_identity,
    validate_semantic_classification_result,
)
from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DispatchRequest,
    DispatchRoute,
    DispatchStatus,
    InputMode,
)
from pca_research_agent.dispatcher.service import Dispatcher


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _result(*, kind: str = "BROAD_RESEARCH", confidence: object = 0.91) -> dict:
    return {
        "request_kind": kind,
        "confidence": confidence,
        "rationale": ["The question asks for a literature evidence map."],
        "subject_types": ["gene_alteration_relationship"],
        "suggested_playbook_families": ["pca.open_research_question"],
    }


def _request(text: str = "What does the literature support about SPOP and ERG?") -> DispatchRequest:
    return DispatchRequest(
        raw_text=text,
        input_mode=InputMode.TEXT,
        context=ConversationContext.RESEARCH_SESSION,
    )


def _artifact(kind: str, path: str) -> dict:
    return {
        "artifact_type": kind,
        "relative_path": path,
        "sha256": _sha(path),
        "byte_size": 10,
        "media_type": "application/json",
    }


def test_strict_classification_rejects_extra_and_boolean_confidence() -> None:
    extra = _result()
    extra["answer"] = "not allowed"
    with pytest.raises(SemanticDispatchBindingError):
        validate_semantic_classification_result(extra)
    with pytest.raises(SemanticDispatchBindingError):
        validate_semantic_classification_result(_result(confidence=True))
    oversized = _result()
    oversized["rationale"] = ["bounded"] * 65
    with pytest.raises(SemanticDispatchBindingError):
        validate_semantic_classification_result(oversized)


def test_bound_dispatch_confidence_floor_and_end_to_end_stop() -> None:
    dispatcher = Dispatcher()
    low = dispatcher.dispatch_bound_assessment(
        _request(),
        validate_semantic_classification_result(_result(confidence=0.79)),
    )
    assert low.status is DispatchStatus.NEEDS_CLARIFICATION
    assert low.route is DispatchRoute.CLARIFICATION
    assert low.requires_scientific_decomposition is False

    broad = dispatcher.dispatch_bound_assessment(
        _request(),
        validate_semantic_classification_result(_result(confidence=0.80)),
    )
    assert broad.status is DispatchStatus.ROUTED
    assert broad.requires_scientific_decomposition is True

    end_to_end = dispatcher.dispatch_bound_assessment(
        _request(),
        validate_semantic_classification_result(
            _result(kind="END_TO_END_RESEARCH", confidence=0.99)
        ),
    )
    assert end_to_end.status is DispatchStatus.NEEDS_CLARIFICATION
    assert end_to_end.requires_scientific_decomposition is False


def test_bound_dispatch_rechecks_hard_gate() -> None:
    dispatcher = Dispatcher()
    decision = dispatcher.dispatch_bound_assessment(
        _request("How should I treat this patient?"),
        validate_semantic_classification_result(_result()),
    )
    assert decision.status is DispatchStatus.BLOCKED_AFTER_BINDING
    assert decision.route is DispatchRoute.BLOCKED


def test_classification_store_round_trip_and_identity_drift(tmp_path) -> None:
    result = _result()
    assessment = validate_semantic_classification_result(result)
    request = _request()
    decision = Dispatcher().dispatch_bound_assessment(request, assessment)
    request_artifact = _artifact(
        "research_task_model_action_request",
        "task/coordinator/model_actions/request.json",
    )
    model_request = {"model_action_request_id": "model_action_request_0123456789abcdef"}
    store = SemanticDispatchClassificationStore(tmp_path)
    bundle = store.persist(
        task_id="task",
        control_session_id="control_session_0123456789abcdef",
        control_session_request_sha256=_sha("request"),
        source_action_intent_event_id="control_event_0123456789abcdef",
        source_action_key_sha256=_sha("action"),
        model_action_request=model_request,
        model_action_request_artifact=request_artifact,
        model_executor_identity_sha256=_sha("executor"),
        structured_result=result,
        dispatch_decision=decision,
    )
    replay = store.persist(
        task_id="task",
        control_session_id="control_session_0123456789abcdef",
        control_session_request_sha256=_sha("request"),
        source_action_intent_event_id="control_event_0123456789abcdef",
        source_action_key_sha256=_sha("action"),
        model_action_request=model_request,
        model_action_request_artifact=request_artifact,
        model_executor_identity_sha256=_sha("executor"),
        structured_result=result,
        dispatch_decision=decision,
    )
    assert replay.classification_id == bundle.classification_id
    assert replay.assessment == assessment
    assert replay.classification["dispatcher_identity"] == semantic_dispatcher_identity()


def test_failure_store_allows_only_one_terminal_per_intent(tmp_path) -> None:
    request_artifact = _artifact(
        "research_task_model_action_request",
        "task/coordinator/model_actions/request.json",
    )
    model_request = {"model_action_request_id": "model_action_request_0123456789abcdef"}
    store = SemanticDispatchClassificationStore(tmp_path)
    first = store.persist_failure(
        task_id="task",
        control_session_id="control_session_0123456789abcdef",
        control_session_request_sha256=_sha("request"),
        source_action_intent_event_id="control_event_0123456789abcdef",
        source_action_key_sha256=_sha("action"),
        model_action_request=model_request,
        model_action_request_artifact=request_artifact,
        model_executor_identity_sha256=_sha("executor"),
        structured_result_sha256=_sha("result"),
        stage_receipts_sha256=_sha("receipts"),
        failure_code="OUTPUT_CONTRACT_INVALID",
        failure_reason="Structured result failed the exact contract.",
    )
    replay = store.persist_failure(
        task_id="task",
        control_session_id="control_session_0123456789abcdef",
        control_session_request_sha256=_sha("request"),
        source_action_intent_event_id="control_event_0123456789abcdef",
        source_action_key_sha256=_sha("action"),
        model_action_request=model_request,
        model_action_request_artifact=request_artifact,
        model_executor_identity_sha256=_sha("executor"),
        structured_result_sha256=_sha("result"),
        stage_receipts_sha256=_sha("receipts"),
        failure_code="OUTPUT_CONTRACT_INVALID",
        failure_reason="Structured result failed the exact contract.",
    )
    assert replay.failure_terminal_id == first.failure_terminal_id
    with pytest.raises(SemanticDispatchBindingError):
        store.persist_failure(
            task_id="task",
            control_session_id="control_session_0123456789abcdef",
            control_session_request_sha256=_sha("request"),
            source_action_intent_event_id="control_event_0123456789abcdef",
            source_action_key_sha256=_sha("action"),
            model_action_request=model_request,
            model_action_request_artifact=request_artifact,
            model_executor_identity_sha256=_sha("executor"),
            structured_result_sha256=_sha("result"),
            stage_receipts_sha256=_sha("receipts"),
            failure_code="HOST_RECEIPT_INVALID",
            failure_reason="Host receipt failed the exact binding.",
        )
