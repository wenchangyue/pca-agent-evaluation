from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.claim_ledger import (
    ClaimLedgerStore,
)


def _entry(record_suffix: str, admitted_at: str) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "record_id": f"claim_record_{record_suffix * 16}",
        "revision": 1,
        "status": "ACTIVE",
        "task_id": "ledger-test",
        "claim_id": f"claim_{record_suffix * 16}",
        "claim_record_type": "UNANSWERED",
        "statement": f"Synthetic record {record_suffix}.",
        "scope": {"outcome": "synthetic"},
        "evidence_pattern": "INSUFFICIENT_EVIDENCE",
        "certainty": "LOW",
        "record_evidence": [
            {
                "pmid": "111",
                "classification": "UNRESOLVED",
                "evidence_span_ids": ["span_synthetic"],
                "rationale": "Synthetic unresolved evidence.",
            }
        ],
        "limitations": ["Synthetic limitation."],
        "report_eligibility": {
            "eligibility": "UNCERTAINTY_STATEMENT_ONLY",
            "certainty_disclosure_required": True,
            "limitations_disclosure_required": True,
            "abstract_conclusion_eligible": False,
        },
        "source_certainty_workflow_id": (
            f"certainty_{record_suffix * 16}"
        ),
        "source_certainty_id": (
            f"certainty_result_{record_suffix * 16}"
        ),
        "source_artifacts": [
            {
                "artifact_type": "evidence_certainty_manifest",
                "relative_path": (
                    f"ledger-test/source/{record_suffix}.json"
                ),
                "sha256": record_suffix * 64,
                "byte_size": 1,
                "media_type": "application/json",
            }
        ],
        "researcher_id": "researcher-one",
        "admitted_at_utc": admitted_at,
        "association_only": True,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }


class ClaimLedgerStoreTests(unittest.TestCase):
    def test_locked_chain_is_reentrant_and_tightens_lock_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = ClaimLedgerStore(root)
            lock_path = root / "ledger-test" / "claim_ledger" / ".append.lock"
            lock_path.parent.mkdir(parents=True)
            lock_path.touch(mode=0o666)
            lock_path.chmod(0o666)

            with store.locked_chain(task_id="ledger-test"):
                snapshot, _ = store.append(
                    task_id="ledger-test",
                    entry=_entry("f", "2026-07-30T09:00:00+00:00"),
                )
                with store.locked_chain(task_id="ledger-test"):
                    self.assertEqual(
                        store.latest(task_id="ledger-test")[0],
                        snapshot,
                    )

            self.assertEqual(lock_path.stat().st_mode & 0o777, 0o600)

    def test_append_is_cumulative_immutable_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = ClaimLedgerStore(root)
            first = _entry("a", "2026-07-30T10:00:00+00:00")
            second = _entry("b", "2026-07-30T11:00:00+00:00")
            snapshot_one, reference_one = store.append(
                task_id="ledger-test",
                entry=first,
            )
            repeated, repeated_reference = store.append(
                task_id="ledger-test",
                entry=first,
            )
            self.assertEqual(repeated, snapshot_one)
            self.assertEqual(repeated_reference, reference_one)
            snapshot_two, reference_two = store.append(
                task_id="ledger-test",
                entry=second,
            )
            self.assertEqual(snapshot_one["version"], 1)
            self.assertEqual(snapshot_two["version"], 2)
            self.assertEqual(
                snapshot_two["previous_snapshot"]["sha256"],
                reference_one.sha256,
            )
            self.assertEqual(
                snapshot_two["entries"],
                [first, second],
            )
            self.assertEqual(
                store.load_reference(reference_two),
                snapshot_two,
            )
            latest_repeat, latest_reference = store.append(
                task_id="ledger-test",
                entry=first,
            )
            self.assertEqual(latest_repeat, snapshot_two)
            self.assertEqual(latest_reference, reference_two)
            changed = deepcopy(first)
            changed["statement"] = "Rewritten immutable record."
            with self.assertRaises(EvidenceArtifactIntegrityError):
                store.append(task_id="ledger-test", entry=changed)
            changed_source = deepcopy(first)
            changed_source["record_id"] = "claim_record_cccccccccccccccc"
            changed_source["statement"] = "Same source, different content."
            with self.assertRaises(EvidenceArtifactIntegrityError):
                store.append(task_id="ledger-test", entry=changed_source)

    def test_rewriting_an_old_snapshot_breaks_chain_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = ClaimLedgerStore(root)
            snapshot, reference = store.append(
                task_id="ledger-test",
                entry=_entry("a", "2026-07-30T10:00:00+00:00"),
            )
            path = root / reference.relative_path
            payload = json.loads(path.read_text())
            payload["entries"][0]["statement"] = "Tampered."
            path.write_text(json.dumps(payload))
            with self.assertRaises(EvidenceArtifactIntegrityError):
                store.latest(task_id="ledger-test")
            self.assertEqual(snapshot["entries"][0]["statement"], "Synthetic record a.")
