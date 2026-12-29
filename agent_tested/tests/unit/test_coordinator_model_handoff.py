from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pca_research_agent.coordinator.model_handoff import (
    ModelActionHandoffError,
    ResearchTaskModelActionStore,
    build_host_model_action_source_binding,
    build_model_action_receipt,
    build_model_action_request,
    model_executor_identity,
)
from pca_research_agent.coordinator.models import ControlAction
from pca_research_agent.coordinator.store import ResearchTaskControlStore
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    write_private,
)

NOW = datetime(2026, 8, 13, 12, 0, tzinfo=UTC)


def _canonical(payload: dict[str, object]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="fixture JSON failed",
    )


def _artifact(
    root: Path,
    *,
    task_id: str,
    filename: str,
    payload: dict[str, object],
    artifact_type: str,
) -> dict[str, object]:
    path = root / task_id / "children" / filename
    path.parent.mkdir(mode=0o700, exist_ok=True)
    content = _canonical(payload)
    write_private(path, content)
    return artifact_reference(
        artifact_type=artifact_type,
        relative_path=path.relative_to(root).as_posix(),
        content=content,
    )


def _started(
    root: Path,
) -> tuple[ResearchTaskControlStore, ResearchTaskModelActionStore]:
    control = ResearchTaskControlStore(root, now=lambda: NOW)
    control.start_session(
        task_id="task-1",
        raw_request="神经内分泌前列腺癌到底有什么特征？",
        conversation_context="RESEARCH_SESSION",
    )
    return control, ResearchTaskModelActionStore(root)


def _request(
    control: ResearchTaskControlStore,
    *,
    executor_sha: str,
) -> dict[str, object]:
    state = control.state("task-1")
    action_key, attempt_label = control.action_identity(
        state=state,
        action_type=ControlAction.DECOMPOSE,
        payload_sha256="2" * 64,
        provider_config_identity_sha256=None,
        decision_recorded_at_utc=None,
        execution_mode="CODEX_HOST_HANDOFF",
        model_executor_identity_sha256=executor_sha,
    )
    assert state.events[0].session_artifact is not None
    return build_model_action_request(
        task_id="task-1",
        control_session_id=state.session.control_session_id,
        action_type=ControlAction.DECOMPOSE,
        action_key_sha256=action_key,
        child_attempt_label=attempt_label,
        context_payload_sha256="2" * 64,
        control_session_artifact=state.events[0].session_artifact,
        control_session_request_sha256=state.session.request_sha256,
        action_predecessor_artifact=None,
        registry_identities={
            "capability_registry": "3" * 64,
            "research_playbook_registry": "4" * 64,
        },
        preexisting_result_ids=("bundle_z", "bundle_a", "bundle_a"),
        model_executor_identity_sha256=executor_sha,
    )


def _stage_receipts(
    *,
    context_sha: str,
    child_sha: str,
    session_sha: str = "8" * 64,
) -> list[dict[str, object]]:
    stages: list[dict[str, object]] = []
    previous: str | None = None
    for index, (name, source_sha, result_sha) in enumerate(
        (
            ("Intent", context_sha, "5" * 64),
            ("QuestionGraph", "6" * 64, "7" * 64),
            ("ScientificReview", "9" * 64, child_sha),
        )
    ):
        stages.append(
            {
                "stage_name": name,
                "host_tool_name": f"host_tool_{index}",
                "host_bridge_contract_version": "0.1.0",
                "source_payload_sha256": source_sha,
                "predecessor_result_sha256": previous,
                "structured_result_sha256": result_sha,
                "model_provider_label": "OpenAI",
                "model_name_label": "gpt-5.6",
                "host_client_label": "Codex",
                "host_session_label_sha256": session_sha,
                "identity_assurance": "PROVIDER_VERIFIED",
                "independence_assurance": "DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
                "runtime_verifiable_model_identity": True,
                "usage_disposition": "UNAVAILABLE",
                "input_tokens": None,
                "output_tokens": None,
                "cost_usd": None,
            }
        )
        previous = result_sha
    return stages


def _evidence_stage_receipts(
    *,
    context_sha: str,
    child_sha: str,
    session_sha: str = "8" * 64,
) -> list[dict[str, object]]:
    return [
        {
            "stage_name": "EvidenceEntryCandidate",
            "host_tool_name": "author_evidence_entry",
            "host_bridge_contract_version": "0.2.0",
            "source_payload_sha256": context_sha,
            "predecessor_result_sha256": None,
            "structured_result_sha256": "a" * 64,
            "model_provider_label": "OpenAI",
            "model_name_label": "gpt-5.6",
            "host_client_label": "Codex",
            "host_session_label_sha256": session_sha,
            "identity_assurance": "SELF_ASSERTED_HOST",
            "independence_assurance": "NOT_APPLICABLE",
            "runtime_verifiable_model_identity": False,
            "usage_disposition": "UNAVAILABLE",
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
        },
        {
            "stage_name": "EvidenceEntryScientificReview",
            "host_tool_name": "review_evidence_entry",
            "host_bridge_contract_version": "0.2.0",
            "source_payload_sha256": "a" * 64,
            "predecessor_result_sha256": "a" * 64,
            "structured_result_sha256": child_sha,
            "model_provider_label": "OpenAI",
            "model_name_label": "gpt-5.6",
            "host_client_label": "Codex",
            "host_session_label_sha256": session_sha,
            "identity_assurance": "SELF_ASSERTED_HOST",
            "independence_assurance": "SAME_SESSION_NOT_INDEPENDENT",
            "runtime_verifiable_model_identity": False,
            "usage_disposition": "UNAVAILABLE",
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
        },
    ]


def test_model_handoff_round_trip_is_deterministic_and_exactly_bound(
    tmp_path: Path,
) -> None:
    control, handoff = _started(tmp_path)
    executor_sha = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="gpt-5.6",
        host_client_label="Codex",
    )
    request = _request(control, executor_sha=executor_sha)
    request_rebuilt = _request(control, executor_sha=executor_sha)
    assert request_rebuilt == request
    assert request["preexisting_result_ids"] == ["bundle_a", "bundle_z"]

    request_artifact = handoff.persist_request(request)
    assert handoff.persist_request(request) == request_artifact
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
            model_action_request_artifact=request_artifact,
        )

    source_binding = build_host_model_action_source_binding(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
    )
    assert source_binding == {
        "schema_version": "0.1.0",
        "source_type": "CODEX_HOST_HANDOFF",
        "task_id": "task-1",
        "action_type": "DECOMPOSE",
        "source_action_intent_event_id": intent.event_id,
        "expected_action_key_sha256": request["action_key_sha256"],
        "child_attempt_label": request["child_attempt_label"],
        "model_action_request_id": request["model_action_request_id"],
        "model_action_request_artifact": request_artifact,
    }

    child_artifact = _artifact(
        tmp_path,
        task_id="task-1",
        filename="decomposition.json",
        payload={
            "bundle_id": "bundle_host_1",
            "source_action_intent_event_id": intent.event_id,
        },
        artifact_type="task_decomposition_bundle",
    )
    receipt = build_model_action_receipt(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
        child_result_type="task_decomposition_bundle",
        child_result_id="bundle_host_1",
        child_artifact=child_artifact,
        stage_receipts=_stage_receipts(
            context_sha="2" * 64,
            child_sha=str(child_artifact["sha256"]),
        ),
    )
    receipt_rebuilt = build_model_action_receipt(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
        child_result_type="task_decomposition_bundle",
        child_result_id="bundle_host_1",
        child_artifact=child_artifact,
        stage_receipts=_stage_receipts(
            context_sha="2" * 64,
            child_sha=str(child_artifact["sha256"]),
        ),
    )
    assert receipt_rebuilt == receipt
    assert (
        receipt["source_action_intent_sha256"]
        == hashlib.sha256(_canonical(intent.to_dict())).hexdigest()
    )
    assert [
        item["independence_assurance"]
        for item in receipt["stage_receipts"]  # type: ignore[index]
    ] == [
        "NOT_APPLICABLE",
        "SAME_SESSION_NOT_INDEPENDENT",
        "SAME_SESSION_NOT_INDEPENDENT",
    ]
    assert all(
        item["identity_assurance"] == "SELF_ASSERTED_HOST"
        and item["runtime_verifiable_model_identity"] is False
        for item in receipt["stage_receipts"]  # type: ignore[index]
    )

    receipt_artifact = handoff.persist_receipt(receipt)
    assert handoff.persist_receipt(receipt) == receipt_artifact
    with control.transaction("task-1") as transaction:
        binding = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="bundle_host_1",
            child_artifact=child_artifact,
            model_action_receipt_artifact=receipt_artifact,
        )

    loaded_request, loaded_request_artifact = handoff.load_request(
        task_id="task-1",
        model_action_request_id=str(request["model_action_request_id"]),
    )
    loaded_receipt, loaded_receipt_artifact = handoff.load_receipt(
        task_id="task-1",
        model_action_receipt_id=str(receipt["model_action_receipt_id"]),
    )
    assert (loaded_request, loaded_request_artifact) == (
        request,
        request_artifact,
    )
    assert (loaded_receipt, loaded_receipt_artifact) == (
        receipt,
        receipt_artifact,
    )
    assert binding.model_action_receipt_artifact == receipt_artifact


def test_evidence_entry_v02_round_trip_is_isolated_from_legacy_actions(
    tmp_path: Path,
) -> None:
    control, handoff = _started(tmp_path)
    decomposition_artifact = _artifact(
        tmp_path,
        task_id="task-1",
        filename="decomposition-source.json",
        payload={"bundle_id": "decomposition_0123456789abcdef"},
        artifact_type="task_decomposition_bundle",
    )
    with control.transaction("task-1") as transaction:
        decomposition_intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            provider_config_identity_sha256="1" * 64,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=decomposition_intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="decomposition_0123456789abcdef",
            child_artifact=decomposition_artifact,
        )
    executor_sha = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="gpt-5.6",
        host_client_label="Codex",
    )
    state = control.state("task-1")
    action_key, attempt_label = control.action_identity(
        state=state,
        action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
        payload_sha256="b" * 64,
        provider_config_identity_sha256=None,
        decision_recorded_at_utc=None,
        execution_mode="CODEX_HOST_HANDOFF",
        model_executor_identity_sha256=executor_sha,
    )
    assert state.events[0].session_artifact is not None
    request = build_model_action_request(
        task_id="task-1",
        control_session_id=state.session.control_session_id,
        action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
        action_key_sha256=action_key,
        child_attempt_label=attempt_label,
        context_payload_sha256="b" * 64,
        control_session_artifact=state.events[0].session_artifact,
        control_session_request_sha256=state.session.request_sha256,
        action_predecessor_artifact=decomposition_artifact,
        registry_identities={
            "capability_registry": "3" * 64,
            "research_playbook_registry": "4" * 64,
            "evidence_runtime_registry": "5" * 64,
        },
        preexisting_result_ids=(),
        model_executor_identity_sha256=executor_sha,
    )
    assert request["schema_version"] == "0.2.0"
    assert str(request["child_attempt_label"]).startswith("m4f-")
    request_artifact = handoff.persist_request(request)
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            payload_sha256="b" * 64,
            expected_action=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
            model_action_request_artifact=request_artifact,
        )
    source_binding = build_host_model_action_source_binding(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
    )
    assert source_binding["schema_version"] == "0.2.0"
    assert source_binding["action_type"] == "AUTHOR_EVIDENCE_ENTRY"

    child_artifact = _artifact(
        tmp_path,
        task_id="task-1",
        filename="evidence-entry-index.json",
        payload={"bundle_id": "evidence_entry_0123456789abcdef"},
        artifact_type="evidence_entry_artifact_index",
    )
    receipt = build_model_action_receipt(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
        child_result_type="evidence_entry_bundle",
        child_result_id="evidence_entry_0123456789abcdef",
        child_artifact=child_artifact,
        stage_receipts=_evidence_stage_receipts(
            context_sha="b" * 64,
            child_sha=str(child_artifact["sha256"]),
        ),
    )
    assert receipt["schema_version"] == "0.2.0"
    receipt_artifact = handoff.persist_receipt(receipt)
    with control.transaction("task-1") as transaction:
        binding = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="evidence_entry_bundle",
            child_result_id="evidence_entry_0123456789abcdef",
            child_artifact=child_artifact,
            model_action_receipt_artifact=receipt_artifact,
        )
    assert binding.schema_version == "5.0.0"


def test_legacy_request_rejects_evidence_runtime_registry_identity(
    tmp_path: Path,
) -> None:
    control, _ = _started(tmp_path)
    executor_sha = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="gpt-5.6",
        host_client_label="Codex",
    )
    state = control.state("task-1")
    action_key, attempt_label = control.action_identity(
        state=state,
        action_type=ControlAction.DECOMPOSE,
        payload_sha256="2" * 64,
        provider_config_identity_sha256=None,
        decision_recorded_at_utc=None,
        execution_mode="CODEX_HOST_HANDOFF",
        model_executor_identity_sha256=executor_sha,
    )
    assert state.events[0].session_artifact is not None
    with pytest.raises(ModelActionHandoffError):
        build_model_action_request(
            task_id="task-1",
            control_session_id=state.session.control_session_id,
            action_type=ControlAction.DECOMPOSE,
            action_key_sha256=action_key,
            child_attempt_label=attempt_label,
            context_payload_sha256="2" * 64,
            control_session_artifact=state.events[0].session_artifact,
            control_session_request_sha256=state.session.request_sha256,
            action_predecessor_artifact=None,
            registry_identities={
                "capability_registry": "3" * 64,
                "evidence_runtime_registry": "5" * 64,
            },
            preexisting_result_ids=(),
            model_executor_identity_sha256=executor_sha,
        )


def test_model_handoff_rejects_stage_chain_and_identity_mutation(
    tmp_path: Path,
) -> None:
    control, handoff = _started(tmp_path)
    executor_sha = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="gpt-5.6",
        host_client_label="Codex",
    )
    request = _request(control, executor_sha=executor_sha)
    request_artifact = handoff.persist_request(request)
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
            model_action_request_artifact=request_artifact,
        )
    child_artifact = _artifact(
        tmp_path,
        task_id="task-1",
        filename="decomposition.json",
        payload={"bundle_id": "bundle_host_1"},
        artifact_type="task_decomposition_bundle",
    )
    broken_stages = _stage_receipts(
        context_sha="2" * 64,
        child_sha=str(child_artifact["sha256"]),
    )
    broken_stages[1]["predecessor_result_sha256"] = "0" * 64
    with pytest.raises(ModelActionHandoffError, match="predecessor chain"):
        build_model_action_receipt(
            request=request,
            request_artifact=request_artifact,
            source_action_intent=intent,
            child_result_type="task_decomposition_bundle",
            child_result_id="bundle_host_1",
            child_artifact=child_artifact,
            stage_receipts=broken_stages,
        )

    mutated = dict(request)
    mutated["context_payload_sha256"] = "0" * 64
    with pytest.raises(ModelActionHandoffError, match="request ID is invalid"):
        handoff.persist_request(mutated)


def test_model_handoff_derives_distinct_session_assurance(tmp_path: Path) -> None:
    control, handoff = _started(tmp_path)
    executor_sha = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="gpt-5.6",
        host_client_label="Codex",
    )
    request = _request(control, executor_sha=executor_sha)
    request_artifact = handoff.persist_request(request)
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
            model_action_request_artifact=request_artifact,
        )
    child_artifact = _artifact(
        tmp_path,
        task_id="task-1",
        filename="decomposition.json",
        payload={"bundle_id": "bundle_host_1"},
        artifact_type="task_decomposition_bundle",
    )
    stages = _stage_receipts(
        context_sha="2" * 64,
        child_sha=str(child_artifact["sha256"]),
    )
    stages[2]["host_session_label_sha256"] = "a" * 64
    receipt = build_model_action_receipt(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
        child_result_type="task_decomposition_bundle",
        child_result_id="bundle_host_1",
        child_artifact=child_artifact,
        stage_receipts=stages,
    )
    assert receipt["stage_receipts"][2]["independence_assurance"] == (
        "DISTINCT_SESSION_SELF_ASSERTED"
    )


def test_model_handoff_never_raises_declared_independence_and_uses_client(
    tmp_path: Path,
) -> None:
    control, handoff = _started(tmp_path)
    executor_sha = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="gpt-5.6",
        host_client_label="Codex",
    )
    request = _request(control, executor_sha=executor_sha)
    request_artifact = handoff.persist_request(request)
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
            model_action_request_artifact=request_artifact,
        )
    child_artifact = _artifact(
        tmp_path,
        task_id="task-1",
        filename="decomposition.json",
        payload={"bundle_id": "bundle_host_1"},
        artifact_type="task_decomposition_bundle",
    )
    stages = _stage_receipts(
        context_sha="2" * 64,
        child_sha=str(child_artifact["sha256"]),
    )
    stages[1]["host_session_label_sha256"] = "a" * 64
    stages[1]["independence_assurance"] = "SAME_SESSION_NOT_INDEPENDENT"
    stages[2]["host_session_label_sha256"] = "b" * 64
    stages[2]["host_client_label"] = "Claude Code"
    receipt = build_model_action_receipt(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
        child_result_type="task_decomposition_bundle",
        child_result_id="bundle_host_1",
        child_artifact=child_artifact,
        stage_receipts=stages,
    )

    assert receipt["stage_receipts"][1]["independence_assurance"] == (
        "SAME_SESSION_NOT_INDEPENDENT"
    )
    assert receipt["stage_receipts"][2]["independence_assurance"] == ("SEPARATE_CALL_SELF_ASSERTED")
    receipt_artifact = handoff.persist_receipt(receipt)
    loaded, loaded_artifact = handoff.load_receipt(
        task_id="task-1",
        model_action_receipt_id=str(receipt["model_action_receipt_id"]),
    )
    assert (loaded, loaded_artifact) == (receipt, receipt_artifact)


@pytest.mark.parametrize("attack", ["symlink", "hardlink", "noncanonical"])
def test_model_action_store_rejects_unsafe_request_files(
    tmp_path: Path,
    attack: str,
) -> None:
    control, handoff = _started(tmp_path)
    executor_sha = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="gpt-5.6",
        host_client_label="Codex",
    )
    request = _request(control, executor_sha=executor_sha)
    artifact = handoff.persist_request(request)
    target = tmp_path / str(artifact["relative_path"])
    original = target.read_bytes()
    target.unlink()
    replacement = target.with_name("replacement.json")
    replacement.write_bytes(original)
    os.chmod(replacement, 0o600)
    if attack == "symlink":
        target.symlink_to(replacement)
    elif attack == "hardlink":
        os.link(replacement, target)
    else:
        target.write_text(json.dumps(request, indent=2), encoding="utf-8")
        os.chmod(target, 0o600)

    with pytest.raises(ModelActionHandoffError):
        handoff.load_request(
            task_id="task-1",
            model_action_request_id=str(request["model_action_request_id"]),
        )


def test_model_action_store_rejects_path_escape(tmp_path: Path) -> None:
    handoff = ResearchTaskModelActionStore(tmp_path)

    with pytest.raises(ModelActionHandoffError, match="task_id is unsafe"):
        handoff.load_request(
            task_id="../outside",
            model_action_request_id="model_action_request_0000000000000000",
        )
