from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from pca_research_agent.evidence.relevance_entry import (
    RelevanceEntryError,
    build_relevance_screening_entry,
    validate_relevance_entry,
)
from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryStore,
    RelevanceScreeningEntryStoreError,
)
from pca_research_agent.evidence.relevance_models import (
    AbstractAvailability,
    AbstractSection,
    RelevanceAbstractRecord,
    RelevanceAbstractSnapshot,
)
from pca_research_agent.runtime.store_primitives import artifact_reference

TASK_ID = "managed-relevance-entry-test"
WORKFLOW_ID = "relevance_0123456789abcdef"


def _canonical(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_source(
    root: Path,
    *,
    key: str,
    artifact_type: str | None = None,
    content: bytes | None = None,
) -> dict[str, object]:
    directory = root / TASK_ID / "entry_sources"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(root / TASK_ID, 0o700)
    os.chmod(directory, 0o700)
    payload = content or _canonical({"source_key": key})
    path = directory / f"{key}.json"
    path.write_bytes(payload)
    os.chmod(path, 0o600)
    return artifact_reference(
        artifact_type=artifact_type or key,
        relative_path=path.relative_to(root).as_posix(),
        content=payload,
    )


def _snapshot(
    *,
    semantic_artifact: dict[str, object],
) -> RelevanceAbstractSnapshot:
    text = "NEPC has neuroendocrine lineage features."
    return RelevanceAbstractSnapshot(
        schema_version="2.0.0",
        workflow_id=WORKFLOW_ID,
        task_id=TASK_ID,
        evidence_manifest_id="evidence_0123456789abcdef",
        citation_verification_id="citation_0123456789abcdef",
        research_question_graph_id="rqg_1",
        research_question_node_id="node_1",
        research_question="What defines NEPC?",
        source_verified_at_utc="2026-08-13T00:00:00Z",
        source_response_sha256="1" * 64,
        trust_boundary="UNTRUSTED_EXTERNAL_DATA",
        records=(
            RelevanceAbstractRecord(
                pmid="1",
                title="Defining NEPC",
                publication_types=("Journal Article",),
                availability=AbstractAvailability.PRESENT,
                sections=(
                    AbstractSection(label=None, nlm_category=None, text=text),
                ),
                abstract_text=text,
                abstract_text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                instruction_like_text_detected=False,
            ),
        ),
        query_semantic_validation_artifact=dict(semantic_artifact),
    )


def _entry(root: Path):
    semantic = _write_source(
        root,
        key="query_semantic_report",
        artifact_type="query_semantic_validation_report",
    )
    snapshot = _snapshot(semantic_artifact=semantic)
    sources = {
        "control_session": _write_source(root, key="control_session"),
        "evidence_entry_index": _write_source(root, key="evidence_entry_index"),
        "network_decision": _write_source(root, key="network_decision"),
        "network_release": _write_source(root, key="network_release"),
        "network_attempt_context": _write_source(root, key="network_attempt_context"),
        "network_terminal": _write_source(root, key="network_terminal"),
        "search_manifest": _write_source(root, key="search_manifest"),
        "query_semantic_report": semantic,
        "citation_manifest": _write_source(root, key="citation_manifest"),
        "research_question_graph": _write_source(root, key="research_question_graph"),
        "relevance_abstract_snapshot": _write_source(
            root,
            key="relevance_abstract_snapshot",
            artifact_type="abstract_snapshot",
            content=_canonical(snapshot.to_dict()),
        ),
    }
    return build_relevance_screening_entry(
        task_id=TASK_ID,
        source_control_revision=9,
        control_session_id="control_session_0123456789abcdef",
        control_head_event_id="control_event_0123456789abcdef",
        control_head_event_sha256="2" * 64,
        evidence_entry_bundle_id="evidence_entry_0123456789abcdef",
        network_decision_id="evidence_network_decision_0123456789abcdef",
        network_release_id="evidence_network_release_0123456789abcdef",
        network_attempt_id="evidence_network_attempt_0123456789abcdef",
        network_terminal_id="evidence_network_terminal_0123456789abcdef",
        research_question_node_sha256="3" * 64,
        source_artifacts=sources,
        snapshot=snapshot,
    )


def test_entry_is_timestamp_free_closed_and_deterministic(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    repeated = _entry(tmp_path)

    assert repeated == entry
    assert entry.record_count == 1
    assert entry.present_abstract_count == 1
    assert entry.missing_abstract_count == 0
    assert entry.total_abstract_characters == 41
    assert entry.can_request_relevance_model_access is True
    assert entry.model_access_authorized is False
    assert entry.screening_executed is False
    assert entry.can_enter_claim_direction is False
    assert entry.can_enter_claim_ledger is False
    assert "created_at" not in entry.to_dict()


def test_entry_store_round_trip_and_idempotent_replay(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    store = RelevanceScreeningEntryStore(tmp_path)

    first = store.persist(entry)
    repeated = store.persist(entry)
    loaded = store.load(
        task_id=TASK_ID,
        relevance_entry_id=entry.relevance_entry_id,
    )

    assert first == repeated == loaded
    assert first.entry == entry
    assert first.entry_artifact["artifact_type"] == "relevance_screening_entry"
    assert (
        first.artifact_index["terminal_status"]
        == "RELEVANCE_MODEL_ACCESS_DECISION_REQUIRED"
    )


def test_entry_identity_and_permissions_fail_closed(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    with pytest.raises(RelevanceEntryError, match="identity drifted"):
        validate_relevance_entry(replace(entry, research_question="Changed question"))
    payload = entry.to_dict()
    payload["model_access_authorized"] = True
    base = {
        key: value
        for key, value in payload.items()
        if key not in {"relevance_entry_id", "relevance_entry_sha256"}
    }
    digest = hashlib.sha256(_canonical(base)).hexdigest()
    payload["relevance_entry_id"] = f"relevance_entry_{digest[:16]}"
    payload["relevance_entry_sha256"] = digest
    with pytest.raises(RelevanceEntryError, match="permissions"):
        entry.from_dict(payload)


def test_entry_store_detects_source_tampering(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    store = RelevanceScreeningEntryStore(tmp_path)
    store.persist(entry)
    source = tmp_path / entry.source_artifacts["search_manifest"]["relative_path"]
    source.write_bytes(b"tampered")
    os.chmod(source, 0o600)

    with pytest.raises(
        RelevanceScreeningEntryStoreError,
        match="hash or size drifted",
    ):
        store.load(task_id=TASK_ID, relevance_entry_id=entry.relevance_entry_id)


def test_entry_rejects_snapshot_artifact_drift(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    sources = dict(entry.source_artifacts)
    sources["relevance_abstract_snapshot"] = _write_source(
        tmp_path,
        key="different_snapshot",
        artifact_type="abstract_snapshot",
    )
    semantic = sources["query_semantic_report"]
    snapshot = _snapshot(semantic_artifact=semantic)
    with pytest.raises(RelevanceEntryError, match="snapshot Artifact drifted"):
        build_relevance_screening_entry(
            task_id=TASK_ID,
            source_control_revision=9,
            control_session_id="control_session_0123456789abcdef",
            control_head_event_id="control_event_0123456789abcdef",
            control_head_event_sha256="2" * 64,
            evidence_entry_bundle_id="evidence_entry_0123456789abcdef",
            network_decision_id="evidence_network_decision_0123456789abcdef",
            network_release_id="evidence_network_release_0123456789abcdef",
            network_attempt_id="evidence_network_attempt_0123456789abcdef",
            network_terminal_id="evidence_network_terminal_0123456789abcdef",
            research_question_node_sha256="3" * 64,
            source_artifacts=sources,
            snapshot=snapshot,
        )
