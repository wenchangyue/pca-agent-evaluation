from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

import pca_research_agent.evidence.network_attempt as network_attempt_module
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptError,
    EvidenceNetworkAttemptEventType,
    EvidenceNetworkAttemptStore,
    EvidenceNetworkOperationKind,
    EvidenceNetworkTerminalClass,
    _attempt_id_from_parts,
    build_evidence_network_attempt_context,
)
from pca_research_agent.evidence.network_release import EvidenceNetworkReleaseStore
from tests.unit.test_evidence_network_release import _release


def _artifact(kind: str, name: str) -> dict[str, object]:
    content = f"{kind}:{name}".encode()
    return {
        "artifact_type": kind,
        "relative_path": f"task/evidence/{name}.json",
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def _context(tmp_path: Path):
    release = _release(tmp_path)
    release_bundle = EvidenceNetworkReleaseStore(tmp_path).persist(release)
    return build_evidence_network_attempt_context(
        release_bundle=release_bundle,
        source_action_intent_event_id="control_event_1234567890abcdef",
        source_action_key_sha256="b" * 64,
        started_at_utc="2026-08-13T19:00:00+00:00",
    )


def test_attempt_context_is_deterministic_and_replays(tmp_path: Path) -> None:
    context = _context(tmp_path)
    store = EvidenceNetworkAttemptStore(tmp_path)

    first = store.start(context)
    second = store.start(context)

    assert first == second
    assert len(first.events) == 1
    assert first.events[0].event_type is EvidenceNetworkAttemptEventType.ATTEMPT_STARTED
    changed_time = replace(context, started_at_utc="2026-08-13T19:00:01+00:00")
    assert changed_time.attempt_id == context.attempt_id
    with pytest.raises(EvidenceNetworkAttemptError, match="identity drifted"):
        store.start(changed_time)


def test_orphan_staging_is_never_adopted_as_an_attempt(tmp_path: Path) -> None:
    context = _context(tmp_path)
    collection = tmp_path / context.task_id / "evidence_network_attempts"
    collection.mkdir(mode=0o700, parents=True)
    orphan = collection / f".{context.attempt_id}.crashed-writer"
    orphan.mkdir(mode=0o700)
    (orphan / "attempt_context.json").write_text("{}\n")
    (orphan / "attempt_context.json").chmod(0o600)

    bundle = EvidenceNetworkAttemptStore(tmp_path).start(context)

    assert bundle.context == context
    assert [event.event_type for event in bundle.events] == [
        EvidenceNetworkAttemptEventType.ATTEMPT_STARTED
    ]
    assert orphan.exists()
    assert (collection / context.attempt_id).is_dir()


def test_attempt_id_golden_uses_frozen_identity_inputs() -> None:
    # The algorithm's golden vector must not depend on the mutable current registry.
    # Live release provenance is covered by _context and the release-store tests.
    identity = {
        "task_id": "task-golden",
        "control_session_id": "session-golden",
        "evidence_entry_bundle_id": "entry-golden",
        "evidence_entry_index_artifact": {"sha256": "a" * 64},
        "decision_id": "decision-golden",
        "decision_artifact": {"sha256": "b" * 64},
        "execution_release_id": "release-golden",
        "execution_release_sha256": "c" * 64,
        "execution_release_artifact": {"sha256": "d" * 64},
        "execution_request_sha256": "e" * 64,
        "attempt_number": 1,
    }
    # Canonical UTF-8 JSON uses sorted keys, compact separators and one final newline.
    assert _attempt_id_from_parts(**identity) == "evidence_network_attempt_3efc164b7a2b8845"
    changed = dict(identity, execution_release_sha256="f" * 64)
    assert _attempt_id_from_parts(**changed) != _attempt_id_from_parts(**identity)


def test_attempt_id_is_pre_intent_and_context_still_binds_intent(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    release_bundle = EvidenceNetworkReleaseStore(tmp_path).load(
        task_id=context.task_id,
        release_id=context.execution_release_id,
    )
    changed_intent = build_evidence_network_attempt_context(
        release_bundle=release_bundle,
        source_action_intent_event_id="control_event_abcdef0123456789",
        source_action_key_sha256="c" * 64,
        started_at_utc="2026-08-13T19:05:00+00:00",
    )

    assert changed_intent.attempt_id == context.attempt_id
    assert changed_intent.context_sha256 != context.context_sha256
    assert changed_intent.source_action_key_sha256 != context.source_action_key_sha256


def test_search_citation_journal_and_terminal_are_bound(tmp_path: Path) -> None:
    context = _context(tmp_path)
    store = EvidenceNetworkAttemptStore(tmp_path)
    store.start(context)
    search_hash = "c" * 64
    citation_hash = "d" * 64
    search_artifact = _artifact("pubmed_search_manifest", "search")
    citation_artifact = _artifact("pubmed_citation_manifest", "citation")

    store.append_event(
        context=context,
        event_type="SEARCH_REQUEST_STARTED",
        occurred_at_utc="2026-08-13T19:00:01+00:00",
        operation_kind="SEARCH",
        generation=1,
        operation_request_sha256=search_hash,
    )
    store.append_event(
        context=context,
        event_type="SEARCH_RESULT_BOUND",
        occurred_at_utc="2026-08-13T19:00:02+00:00",
        operation_kind="SEARCH",
        generation=1,
        operation_request_sha256=search_hash,
        result_artifact=search_artifact,
    )
    store.append_event(
        context=context,
        event_type="CITATION_REQUEST_STARTED",
        occurred_at_utc="2026-08-13T19:00:03+00:00",
        operation_kind="CITATION",
        generation=1,
        operation_request_sha256=citation_hash,
    )
    store.append_event(
        context=context,
        event_type="CITATION_RESULT_BOUND",
        occurred_at_utc="2026-08-13T19:00:04+00:00",
        operation_kind="CITATION",
        generation=1,
        operation_request_sha256=citation_hash,
        result_artifact=citation_artifact,
    )
    store.append_event(
        context=context,
        event_type="ATTEMPT_COMPLETED",
        occurred_at_utc="2026-08-13T19:00:05+00:00",
    )
    first = store.publish_terminal(
        context=context,
        terminal_class="SEARCH_CITATION_COMPLETE",
        completed_at_utc="2026-08-13T19:00:05+00:00",
        search_manifest_artifact=search_artifact,
        citation_manifest_artifact=citation_artifact,
        search_status="COMPLETE",
        citation_status="VERIFIED",
        request_count=3,
        network_generations={"SEARCH": 1, "CITATION": 1},
    )
    second = store.publish_terminal(
        context=context,
        terminal_class="SEARCH_CITATION_COMPLETE",
        completed_at_utc="2026-08-13T19:00:05+00:00",
        search_manifest_artifact=search_artifact,
        citation_manifest_artifact=citation_artifact,
        search_status="COMPLETE",
        citation_status="VERIFIED",
        request_count=3,
        network_generations={"SEARCH": 1, "CITATION": 1},
    )

    assert first == second
    assert first.terminal is not None
    assert first.terminal.terminal_class is EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
    assert [event.sequence for event in first.events] == [1, 2, 3, 4, 5, 6]
    assert first.artifact_index is not None
    with pytest.raises(EvidenceNetworkAttemptError, match="immutable"):
        store.append_event(
            context=context,
            event_type="ATTEMPT_FAILED",
            occurred_at_utc="2026-08-13T19:00:06+00:00",
            normalized_failure_code="LATE_FAILURE",
        )


def test_unknown_network_outcome_requires_explicit_recovery(tmp_path: Path) -> None:
    context = _context(tmp_path)
    store = EvidenceNetworkAttemptStore(tmp_path)
    store.start(context)
    request_hash = "e" * 64
    store.append_event(
        context=context,
        event_type="SEARCH_REQUEST_STARTED",
        occurred_at_utc="2026-08-13T19:00:01+00:00",
        operation_kind="SEARCH",
        generation=1,
        operation_request_sha256=request_hash,
    )
    with pytest.raises(EvidenceNetworkAttemptError, match="preceding request"):
        store.append_event(
            context=context,
            event_type="SEARCH_RESULT_BOUND",
            occurred_at_utc="2026-08-13T19:00:02+00:00",
            operation_kind="SEARCH",
            generation=2,
            operation_request_sha256=request_hash,
            result_artifact=_artifact("pubmed_search_manifest", "wrong-generation"),
        )
    store.append_event(
        context=context,
        event_type="ATTEMPT_FAILED",
        occurred_at_utc="2026-08-13T19:00:02+00:00",
        normalized_failure_code="NETWORK_OUTCOME_UNKNOWN",
    )
    terminal = store.publish_terminal(
        context=context,
        terminal_class="NETWORK_OUTCOME_UNKNOWN",
        completed_at_utc="2026-08-13T19:00:02+00:00",
        request_count=1,
        network_generations={"SEARCH": 1},
        normalized_failure_code="NETWORK_OUTCOME_UNKNOWN",
    )
    assert terminal.terminal is not None
    assert terminal.terminal.normalized_failure_code == "NETWORK_OUTCOME_UNKNOWN"


def test_explicit_recovery_authorizes_only_same_request_next_generation(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    store = EvidenceNetworkAttemptStore(tmp_path)
    store.start(context)
    request_hash = "9" * 64
    store.append_event(
        context=context,
        event_type="SEARCH_REQUEST_STARTED",
        occurred_at_utc="2026-08-13T19:10:01+00:00",
        operation_kind="SEARCH",
        generation=1,
        operation_request_sha256=request_hash,
    )

    first = store.authorize_repeat(
        context=context,
        operation_kind="SEARCH",
        source_generation=1,
        operation_request_sha256=request_hash,
        operator_id="local-operator-1",
        decision_reason="The prior read-only response was not attributable.",
        authorized_at_utc="2026-08-13T19:10:02+00:00",
    )
    replay = store.authorize_repeat(
        context=context,
        operation_kind="SEARCH",
        source_generation=1,
        operation_request_sha256=request_hash,
        operator_id="local-operator-1",
        decision_reason="The prior read-only response was not attributable.",
        authorized_at_utc="2026-08-13T19:10:03+00:00",
    )

    assert replay == first
    assert first.decision.authorized_generation == 2
    assert first.decision.operator_assurance == "SELF_ASSERTED_LOCAL_OPERATOR"
    assert len(store.load(task_id=context.task_id, attempt_id=context.attempt_id).events) == 3
    with pytest.raises(EvidenceNetworkAttemptError, match="differs from recovery"):
        store.append_event(
            context=context,
            event_type="SEARCH_REQUEST_STARTED",
            occurred_at_utc="2026-08-13T19:10:04+00:00",
            operation_kind="SEARCH",
            generation=2,
            operation_request_sha256="8" * 64,
        )
    store.append_event(
        context=context,
        event_type="SEARCH_REQUEST_STARTED",
        occurred_at_utc="2026-08-13T19:10:04+00:00",
        operation_kind="SEARCH",
        generation=2,
        operation_request_sha256=request_hash,
    )


def test_journal_tamper_and_hardlink_fail_closed(tmp_path: Path) -> None:
    context = _context(tmp_path)
    store = EvidenceNetworkAttemptStore(tmp_path)
    store.start(context)
    target = tmp_path / context.task_id / "evidence_network_attempts" / context.attempt_id
    journal = target / "events.jsonl"
    content = journal.read_bytes()
    journal.write_bytes(content.replace(b"ATTEMPT_STARTED", b"ATTEMPT_FAILED"))
    with pytest.raises(EvidenceNetworkAttemptError):
        store.load(task_id=context.task_id, attempt_id=context.attempt_id)

    journal.write_bytes(content)
    hardlink = tmp_path / "journal-hardlink"
    hardlink.hardlink_to(journal)
    with pytest.raises(EvidenceNetworkAttemptError, match="unsafe"):
        store.load(task_id=context.task_id, attempt_id=context.attempt_id)


def test_citation_cannot_start_before_search_result(tmp_path: Path) -> None:
    context = _context(tmp_path)
    store = EvidenceNetworkAttemptStore(tmp_path)
    store.start(context)
    with pytest.raises(EvidenceNetworkAttemptError, match="order"):
        store.append_event(
            context=context,
            event_type="CITATION_REQUEST_STARTED",
            occurred_at_utc="2026-08-13T19:00:01+00:00",
            operation_kind=EvidenceNetworkOperationKind.CITATION,
            generation=1,
            operation_request_sha256="f" * 64,
        )


def test_terminal_publish_crash_before_index_is_repaired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context(tmp_path)
    store = EvidenceNetworkAttemptStore(tmp_path)
    store.start(context)
    search_hash = "c" * 64
    search_artifact = _artifact("pubmed_search_manifest", "partial-search")
    store.append_event(
        context=context,
        event_type="SEARCH_REQUEST_STARTED",
        occurred_at_utc="2026-08-13T19:20:01+00:00",
        operation_kind="SEARCH",
        generation=1,
        operation_request_sha256=search_hash,
    )
    store.append_event(
        context=context,
        event_type="SEARCH_RESULT_BOUND",
        occurred_at_utc="2026-08-13T19:20:02+00:00",
        operation_kind="SEARCH",
        generation=1,
        operation_request_sha256=search_hash,
        result_artifact=search_artifact,
    )
    store.append_event(
        context=context,
        event_type="ATTEMPT_COMPLETED",
        occurred_at_utc="2026-08-13T19:20:03+00:00",
    )
    original_replace = network_attempt_module.os.replace
    replace_count = 0

    def crash_on_index(source, target):
        nonlocal replace_count
        replace_count += 1
        if replace_count == 2:
            raise RuntimeError("crash before index publish")
        return original_replace(source, target)

    monkeypatch.setattr(network_attempt_module.os, "replace", crash_on_index)
    with pytest.raises(RuntimeError, match="crash before index"):
        store.publish_terminal(
            context=context,
            terminal_class="SEARCH_VALIDATION_BLOCKED",
            completed_at_utc="2026-08-13T19:20:03+00:00",
            search_manifest_artifact=search_artifact,
            search_status="PARTIAL",
            request_count=1,
            network_generations={"SEARCH": 1},
        )
    monkeypatch.setattr(network_attempt_module.os, "replace", original_replace)

    repaired = store.load(task_id=context.task_id, attempt_id=context.attempt_id)

    assert repaired.terminal is not None
    assert repaired.artifact_index is not None
    assert repaired.artifact_index_artifact is not None
    assert repaired.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_VALIDATION_BLOCKED
    )
