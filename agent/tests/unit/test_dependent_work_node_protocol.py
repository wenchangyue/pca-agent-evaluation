from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from pca_research_agent.coordinator.dependent_invocation import (
    DependentInvocationError,
    DependentInvocationRegistration,
    DependentWorkNodeInvocationRegistry,
    adopt_source_analysis_verifier,
)
from pca_research_agent.planning.dependent_protocol import (
    DependentProtocolError,
    DependentProtocolStore,
    build_dependent_attempt_context,
    build_terminal_record,
    validate_context_predecessor,
    validate_dependent_attempt_context_identity,
    validate_terminal_record_identity,
)


def _artifact(artifact_type: str, relative_path: str) -> dict[str, object]:
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": "1" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }


def _registration() -> DependentInvocationRegistration:
    return DependentInvocationRegistration(
        capability_id="pca.test.verifier",
        capability_version="0.1.0",
        adapter="tests.TestVerifier",
        io_contract_id="pca.io.test",
        io_contract_version="1.0.0",
        io_contract_sha256="2" * 64,
        terminal_protocol="OPTIONAL_VERIFIER",
        invocation_kind="SOURCE_ANALYSIS_ID",
        result_artifact_type="test_verifier_manifest",
        result_schema_version="1.0.0",
        requires_leaf=True,
        factory=lambda: SimpleNamespace(),
    )


def _context_inputs() -> tuple[dict, dict, dict, dict]:
    scope = {
        "schema_version": "1.0.0",
        "delivery_scope_contract_id": "delivery_scope_contract_1111111111111111",
        "delivery_scope_version": 1,
        "delivery_scope_contract_artifact": _artifact(
            "research_task_delivery_scope_contract", "task/scope/contract.json"
        ),
        "delivery_scope_approval_id": "delivery_scope_decision_1111111111111111",
        "delivery_scope_approval_artifact": _artifact(
            "research_task_delivery_scope_approval_manifest",
            "task/scope/approval.json",
        ),
        "scope_item_id": "scope_1111111111111111",
        "scope_item_sha256": "3" * 64,
        "required_delivery_item_digests": [],
    }
    release_artifact = _artifact(
        "work_node_execution_release", "task/execution_releases/release.json"
    )
    binding_artifact = _artifact(
        "work_node_input_binding", "task/work_node_input_bindings/binding.json"
    )
    release = {
        "schema_version": "3.0.0",
        "status": "READY_FOR_DEPENDENT_EXECUTION",
        "task_id": "task-protocol",
        "plan_id": "plan_1111111111111111",
        "plan_version": 1,
        "work_node_id": "work_2222222222222222",
        "capability_id": "pca.test.verifier",
        "capability_version": "0.1.0",
        "scope_binding": scope,
        "execution_event_count": 1,
        "execution_event_head_id": "plan_event_1111111111111111",
        "attempt_number_to_claim": 1,
        "execution_release_id": "execution_release_1111111111111111",
        "input_disposition": {
            "input_disposition_id": "input_disposition_1111111111111111"
        },
        "work_node_input_binding_id": "input_binding_1111111111111111",
        "work_node_input_binding_artifact": binding_artifact,
        "io_contract_id": "pca.io.test",
        "io_contract_version": "1.0.0",
        "io_contract_sha256": "2" * 64,
        "terminal_protocol": "OPTIONAL_VERIFIER",
        "dependent_invocation_registry_sha256": "4" * 64,
        "invocation_registration_id": "dependent_invocation_1111111111111111",
        "invocation_registration_sha256": "5" * 64,
    }
    binding = {
        "work_node_input_binding_id": "input_binding_1111111111111111",
        "source_bundle_bindings": [
            {"adapter_projection": {"analysis_id": "analysis_1111111111111111"}}
        ],
    }
    started = {
        "event_type": "EXECUTION_STARTED",
        "sequence": 2,
        "previous_event_id": "plan_event_1111111111111111",
        "task_id": "task-protocol",
        "plan_id": "plan_1111111111111111",
        "work_node_id": "work_2222222222222222",
        "attempt_id": "attempt_1111111111111111",
        "attempt_number": 1,
        "scope_binding": scope,
    }
    return release, release_artifact, binding, started


def test_registry_identity_is_stable_and_duplicate_registration_fails() -> None:
    first = DependentWorkNodeInvocationRegistry((_registration(),))
    second = DependentWorkNodeInvocationRegistry((_registration(),))
    assert first.registry_sha256 == second.registry_sha256
    assert first.registrations()[0].registration_id == second.registrations()[0].registration_id
    with pytest.raises(DependentInvocationError) as caught:
        DependentWorkNodeInvocationRegistry((_registration(), _registration()))
    assert caught.value.code == "DEPENDENT_INVOCATION_AMBIGUOUS"

    registration = first.registrations()[0]
    with pytest.raises(DependentInvocationError) as frozen:
        first.exact(
            registry_sha256="0" * 64,
            registration_id=registration.registration_id,
            registration_sha256=registration.registration_sha256,
        )
    assert frozen.value.code == "DEPENDENT_INVOCATION_UNTRUSTED"


def test_context_rejects_non_v3_release() -> None:
    release, release_artifact, binding, started = _context_inputs()
    release["schema_version"] = "2.0.0"
    with pytest.raises(DependentProtocolError) as caught:
        build_dependent_attempt_context(
            release=release,
            release_artifact=release_artifact,
            binding=binding,
            started_event=started,
            question_node_id="question_1",
        )
    assert caught.value.code == "DEPENDENT_CONTEXT_RELEASE_UNTRUSTED"


def test_context_identity_predecessor_and_write_once_store(tmp_path: Path) -> None:
    release, release_artifact, binding, started = _context_inputs()
    context = build_dependent_attempt_context(
        release=release,
        release_artifact=release_artifact,
        binding=binding,
        started_event=started,
        question_node_id="question_1",
    )
    validate_dependent_attempt_context_identity(context)
    validate_context_predecessor(
        context=context,
        release=release,
        release_artifact=release_artifact,
        binding=binding,
        started_event=started,
    )
    store = DependentProtocolStore(tmp_path)
    persisted, reference = store.persist_context(context)
    loaded, loaded_reference = store.load_context(
        task_id="task-protocol",
        plan_id="plan_1111111111111111",
        attempt_context_id=context["attempt_context_id"],
    )
    assert loaded == persisted == context
    assert loaded_reference == reference
    context_path = tmp_path / reference["relative_path"]
    assert stat.S_IMODE(context_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(context_path.parent.stat().st_mode) == 0o700

    tampered = dict(context)
    tampered["attempt_number"] = 2
    with pytest.raises(DependentProtocolError):
        validate_dependent_attempt_context_identity(tampered)

    changed_start = dict(started)
    changed_start["previous_event_id"] = "plan_event_2222222222222222"
    with pytest.raises(DependentProtocolError) as caught:
        validate_context_predecessor(
            context=context,
            release=release,
            release_artifact=release_artifact,
            binding=binding,
            started_event=changed_start,
        )
    assert caught.value.code == "DEPENDENT_RELEASE_PREDECESSOR_MISMATCH"


def test_protocol_store_recovers_empty_identity_directory(tmp_path: Path) -> None:
    release, release_artifact, binding, started = _context_inputs()
    context = build_dependent_attempt_context(
        release=release,
        release_artifact=release_artifact,
        binding=binding,
        started_event=started,
        question_node_id="question_1",
    )
    directory = (
        tmp_path
        / str(context["task_id"])
        / "plans"
        / str(context["plan_id"])
        / "execution"
        / "dependent_contexts"
        / str(context["attempt_context_id"])
    )
    current = tmp_path
    for component in directory.relative_to(tmp_path).parts:
        current /= component
        current.mkdir(mode=0o700)

    persisted, reference = DependentProtocolStore(tmp_path).persist_context(context)

    assert persisted == context
    assert (tmp_path / str(reference["relative_path"])).is_file()


def test_adopter_rejects_path_escape_before_filesystem_lookup(tmp_path: Path) -> None:
    registration = DependentWorkNodeInvocationRegistry().registrations()[0]
    with pytest.raises(DependentInvocationError) as caught:
        adopt_source_analysis_verifier(
            registration=registration,
            task_id="/tmp/escape",
            runs_root=tmp_path,
            analysis_id="analysis_1111111111111111",
            verification_id="verification_1111111111111111",
            attempt_context={},
        )
    assert caught.value.code == "DEPENDENT_INVOCATION_PATH_INVALID"


def test_protocol_store_rejects_symlink_noncanonical_and_open_permissions(
    tmp_path: Path,
) -> None:
    release, release_artifact, binding, started = _context_inputs()
    context = build_dependent_attempt_context(
        release=release,
        release_artifact=release_artifact,
        binding=binding,
        started_event=started,
        question_node_id="question_1",
    )

    symlink_root = tmp_path / "symlink-case"
    symlink_root.mkdir(mode=0o700)
    outside = tmp_path / "outside-task"
    outside.mkdir(mode=0o700)
    os.symlink(outside, symlink_root / "task-protocol")
    with pytest.raises(DependentProtocolError):
        DependentProtocolStore(symlink_root).persist_context(context)

    canonical_root = tmp_path / "canonical-case"
    canonical_root.mkdir(mode=0o700)
    _, reference = DependentProtocolStore(canonical_root).persist_context(context)
    context_path = canonical_root / str(reference["relative_path"])
    context_path.write_text(json.dumps(context, indent=2), encoding="utf-8")
    with pytest.raises(DependentProtocolError) as noncanonical:
        DependentProtocolStore(canonical_root).load_context(
            task_id=str(context["task_id"]),
            plan_id=str(context["plan_id"]),
            attempt_context_id=str(context["attempt_context_id"]),
        )
    assert noncanonical.value.code == "DEPENDENT_PROTOCOL_NONCANONICAL"

    permissions_root = tmp_path / "permissions-case"
    permissions_root.mkdir(mode=0o700)
    _, permissions_reference = DependentProtocolStore(
        permissions_root
    ).persist_context(context)
    permissions_path = permissions_root / str(
        permissions_reference["relative_path"]
    )
    permissions_path.parent.chmod(0o755)
    with pytest.raises(DependentProtocolError):
        DependentProtocolStore(permissions_root).load_context(
            task_id=str(context["task_id"]),
            plan_id=str(context["plan_id"]),
            attempt_context_id=str(context["attempt_context_id"]),
        )


@pytest.mark.parametrize(
    ("status", "outcome"),
    (("PASS", "COMPLETED"), ("BLOCKED", "BLOCKED")),
)
def test_terminal_record_keeps_optional_only_boundary(
    status: str,
    outcome: str,
) -> None:
    release, release_artifact, binding, started = _context_inputs()
    context = build_dependent_attempt_context(
        release=release,
        release_artifact=release_artifact,
        binding=binding,
        started_event=started,
        question_node_id="question_1",
    )
    context_artifact = _artifact(
        "dependent_work_node_attempt_context", "task/context.json"
    )
    terminal = build_terminal_record(
        context=context,
        context_artifact=context_artifact,
        binding_artifact=release["work_node_input_binding_artifact"],
        verifier_manifest={
            "status": status,
            "completed_at_utc": "2026-08-13T12:00:00+00:00",
        },
        verifier_manifest_artifact=_artifact(
            "optional_cox_verifier_manifest", "task/verifier/manifest.json"
        ),
        verifier_index_artifact=_artifact(
            "optional_cox_verifier_artifact_index", "task/verifier/index.json"
        ),
        context_snapshot_artifact=_artifact(
            "dependent_work_node_attempt_context", "task/verifier/context.json"
        ),
    )
    validate_terminal_record_identity(terminal)
    assert terminal["work_node_outcome"] == outcome
    assert terminal["releases_dependents"] is False
    assert terminal["can_change_primary_result"] is False
    assert terminal["can_enter_claim_ledger"] is False
