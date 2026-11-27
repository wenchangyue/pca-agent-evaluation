from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from pca_research_agent.evidence.entry import (
    build_evidence_entry_scientific_review,
)
from pca_research_agent.evidence.entry_store import (
    EvidenceEntryBundleStore,
    EvidenceEntryBundleStoreError,
)
from tests.unit.test_evidence_entry import _candidate, _review_payload


def _approved_pair():
    candidate = _candidate()
    review = build_evidence_entry_scientific_review(
        candidate=candidate,
        payload=_review_payload(),
        reviewer_session_id=candidate.control_session_id,
        reviewer_model_executor_identity_sha256=(candidate.model_executor_identity_sha256),
    )
    return candidate, review


def test_store_persists_and_replays_one_content_addressed_bundle() -> None:
    candidate, review = _approved_pair()
    with TemporaryDirectory() as directory:
        store = EvidenceEntryBundleStore(Path(directory) / "runs")

        first = store.persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )
        second = store.persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )
        loaded = store.load(
            task_id=candidate.task_id,
            evidence_entry_bundle_id=first.evidence_entry_bundle_id,
        )

        assert second.evidence_entry_bundle_id == first.evidence_entry_bundle_id
        assert loaded == first
        assert loaded.artifact_index["terminal_status"] == ("RESEARCHER_DECISION_REQUIRED")
        assert loaded.manifest["network_execution_authorized"] is False
        bundle_dir = (
            Path(directory)
            / "runs"
            / candidate.task_id
            / "evidence_entries"
            / first.evidence_entry_bundle_id
        )
        assert oct(bundle_dir.stat().st_mode & 0o777) == "0o700"
        assert all(oct(path.stat().st_mode & 0o777) == "0o600" for path in bundle_dir.iterdir())


def test_store_rejects_candidate_tamper_even_when_json_is_canonical() -> None:
    candidate, review = _approved_pair()
    with TemporaryDirectory() as directory:
        root = Path(directory) / "runs"
        store = EvidenceEntryBundleStore(root)
        bundle = store.persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )
        path = (
            root
            / candidate.task_id
            / "evidence_entries"
            / bundle.evidence_entry_bundle_id
            / "evidence_entry_candidate.json"
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["query"] = "tampered"
        path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        path.chmod(0o600)

        with pytest.raises(EvidenceEntryBundleStoreError):
            store.load(
                task_id=candidate.task_id,
                evidence_entry_bundle_id=bundle.evidence_entry_bundle_id,
            )


def test_store_rejects_hard_linked_artifact() -> None:
    candidate, review = _approved_pair()
    with TemporaryDirectory() as directory:
        root = Path(directory) / "runs"
        store = EvidenceEntryBundleStore(root)
        bundle = store.persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )
        path = (
            root
            / candidate.task_id
            / "evidence_entries"
            / bundle.evidence_entry_bundle_id
            / "evidence_entry_candidate.json"
        )
        os.link(path, Path(directory) / "second-link.json")

        with pytest.raises(EvidenceEntryBundleStoreError, match="unsafe"):
            store.load(
                task_id=candidate.task_id,
                evidence_entry_bundle_id=bundle.evidence_entry_bundle_id,
            )


def test_store_rejects_symlinked_or_wide_permission_artifact() -> None:
    candidate, review = _approved_pair()
    with TemporaryDirectory() as directory:
        root = Path(directory) / "runs"
        store = EvidenceEntryBundleStore(root)
        bundle = store.persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )
        bundle_dir = root / candidate.task_id / "evidence_entries" / bundle.evidence_entry_bundle_id
        candidate_path = bundle_dir / "evidence_entry_candidate.json"
        candidate_path.chmod(0o644)
        with pytest.raises(EvidenceEntryBundleStoreError, match="unsafe"):
            store.load(
                task_id=candidate.task_id,
                evidence_entry_bundle_id=bundle.evidence_entry_bundle_id,
            )

        candidate_path.chmod(0o600)
        real_path = Path(directory) / "candidate-real.json"
        candidate_path.rename(real_path)
        candidate_path.symlink_to(real_path)
        with pytest.raises(EvidenceEntryBundleStoreError, match="unsafe"):
            store.load(
                task_id=candidate.task_id,
                evidence_entry_bundle_id=bundle.evidence_entry_bundle_id,
            )


def test_store_rejects_credential_field_before_persistence() -> None:
    candidate = _candidate({"api_key": "must-not-be-persisted"})
    review = build_evidence_entry_scientific_review(
        candidate=candidate,
        payload=_review_payload(),
        reviewer_session_id=candidate.control_session_id,
        reviewer_model_executor_identity_sha256=(candidate.model_executor_identity_sha256),
    )
    with (
        TemporaryDirectory() as directory,
        pytest.raises(EvidenceEntryBundleStoreError, match="credential field"),
    ):
        EvidenceEntryBundleStore(Path(directory) / "runs").persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )


def test_store_rejects_task_id_path_escape() -> None:
    candidate, review = _approved_pair()
    with (
        TemporaryDirectory() as directory,
        pytest.raises(EvidenceEntryBundleStoreError, match="Invalid Evidence-entry task_id"),
    ):
        EvidenceEntryBundleStore(Path(directory) / "runs").persist(
            task_id="../outside",
            candidate=candidate,
            scientific_review=review,
        )


def test_store_rejects_unexpected_bundle_file() -> None:
    candidate, review = _approved_pair()
    with TemporaryDirectory() as directory:
        root = Path(directory) / "runs"
        store = EvidenceEntryBundleStore(root)
        bundle = store.persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )
        bundle_dir = (
            root
            / candidate.task_id
            / "evidence_entries"
            / bundle.evidence_entry_bundle_id
        )
        unexpected = bundle_dir / ".DS_Store"
        unexpected.write_bytes(b"")
        unexpected.chmod(0o600)

        with pytest.raises(EvidenceEntryBundleStoreError, match="file set changed"):
            store.load(
                task_id=candidate.task_id,
                evidence_entry_bundle_id=bundle.evidence_entry_bundle_id,
            )


def test_concurrent_identical_persistence_returns_one_bundle() -> None:
    candidate, review = _approved_pair()
    with TemporaryDirectory() as directory:
        root = Path(directory) / "runs"

        def persist_once() -> str:
            return (
                EvidenceEntryBundleStore(root)
                .persist(
                    task_id=candidate.task_id,
                    candidate=candidate,
                    scientific_review=review,
                )
                .evidence_entry_bundle_id
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            bundle_ids = tuple(executor.map(lambda _: persist_once(), range(2)))

        assert len(set(bundle_ids)) == 1
        bundles = [
            path
            for path in (root / candidate.task_id / "evidence_entries").iterdir()
            if path.is_dir()
        ]
        assert [path.name for path in bundles] == [bundle_ids[0]]


def test_store_refuses_nonapproved_review() -> None:
    candidate, _ = _approved_pair()
    payload = _review_payload()
    payload["overall_recommendation"] = "REVISION_REQUIRED"
    payload["revision_instructions"] = ["Revise the entity clause."]
    review = build_evidence_entry_scientific_review(
        candidate=candidate,
        payload=payload,
        reviewer_session_id="second-session",
        reviewer_model_executor_identity_sha256="3" * 64,
    )
    with (
        TemporaryDirectory() as directory,
        pytest.raises(EvidenceEntryBundleStoreError, match="Only approved"),
    ):
        EvidenceEntryBundleStore(Path(directory) / "runs").persist(
            task_id=candidate.task_id,
            candidate=candidate,
            scientific_review=review,
        )
