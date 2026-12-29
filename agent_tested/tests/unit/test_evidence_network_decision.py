from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pca_research_agent.evidence.entry_store import EvidenceEntryBundleStore
from pca_research_agent.evidence.network_decision import (
    EVIDENCE_NETWORK_CONFIRMATIONS,
    EvidenceNetworkDecisionError,
    EvidenceNetworkDecisionStore,
    build_evidence_network_researcher_decision,
)
from tests.unit.test_evidence_entry_store import _approved_pair


def _entry(tmp_path: Path):
    candidate, review = _approved_pair()
    return EvidenceEntryBundleStore(tmp_path).persist(
        task_id=candidate.task_id,
        candidate=candidate,
        scientific_review=review,
    )


def _confirmations(value: bool) -> dict[str, bool]:
    return {key: value for key in EVIDENCE_NETWORK_CONFIRMATIONS}


def _decision(entry, action: str = "APPROVE"):
    return build_evidence_network_researcher_decision(
        entry=entry,
        action=action,
        researcher_id="researcher-local-1",
        decision_reason=(
            "Run only the exact reviewed bibliographic request."
            if action == "APPROVE"
            else "Do not run this network request."
        ),
        confirmations=_confirmations(action == "APPROVE"),
        decided_at_utc="2026-08-13T18:00:00+00:00",
    )


def test_approved_decision_is_content_stable_and_replayable(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    decision = _decision(entry)
    store = EvidenceNetworkDecisionStore(tmp_path)

    first = store.persist(entry=entry, decision=decision)
    second = store.persist(entry=entry, decision=decision)
    loaded = store.load(
        task_id=entry.task_id,
        evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
    )

    assert first == second == loaded
    assert loaded.decision.action == "APPROVE"
    assert all(loaded.decision.confirmations.values())
    assert loaded.decision.researcher_assurance == "SELF_ASSERTED_LOCAL_RESEARCHER"


def test_reject_requires_all_false_and_cannot_coexist_with_approve(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    approved = _decision(entry)
    rejected = _decision(entry, "REJECT")
    store = EvidenceNetworkDecisionStore(tmp_path)
    store.persist(entry=entry, decision=approved)

    with pytest.raises(EvidenceNetworkDecisionError, match="another final"):
        store.persist(entry=entry, decision=rejected)
    with pytest.raises(EvidenceNetworkDecisionError, match="conflict"):
        build_evidence_network_researcher_decision(
            entry=entry,
            action="REJECT",
            researcher_id="researcher-local-1",
            decision_reason="Reject it.",
            confirmations=_confirmations(True),
            decided_at_utc="2026-08-13T18:00:00+00:00",
        )


def test_decision_rejects_changed_exact_entry_identity(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    decision = _decision(entry)
    forged = replace(decision, query_sha256="f" * 64)

    with pytest.raises(EvidenceNetworkDecisionError, match="deterministic"):
        EvidenceNetworkDecisionStore(tmp_path).persist(entry=entry, decision=forged)


def test_decision_store_rejects_tamper_and_extra_file(tmp_path: Path) -> None:
    entry = _entry(tmp_path)
    store = EvidenceNetworkDecisionStore(tmp_path)
    bundle = store.persist(entry=entry, decision=_decision(entry))
    root = (
        tmp_path / entry.task_id / "evidence_network" / "decisions" / entry.evidence_entry_bundle_id
    )
    decision_path = root / "evidence_network_researcher_decision.json"
    payload = json.loads(decision_path.read_text(encoding="utf-8"))
    payload["decision_reason"] = "tampered"
    decision_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    decision_path.chmod(0o600)
    with pytest.raises(EvidenceNetworkDecisionError):
        store.load(
            task_id=entry.task_id,
            evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
        )

    decision_path.write_bytes(
        json.dumps(
            bundle.decision.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\n"
    )
    decision_path.chmod(0o600)
    extra = root / ".DS_Store"
    extra.write_bytes(b"")
    extra.chmod(0o600)
    with pytest.raises(EvidenceNetworkDecisionError, match="file set"):
        store.load(
            task_id=entry.task_id,
            evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
        )
