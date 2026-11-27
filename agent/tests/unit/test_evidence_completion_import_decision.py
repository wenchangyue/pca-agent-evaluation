from __future__ import annotations

import hashlib
import json
import os
import shutil
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jsonschema

from pca_research_agent.planning.evidence_completion_import import (
    EvidenceCompletionImportCheckError,
    EvidenceCompletionImportCheckStore,
    EvidenceCompletionImportDeterministicChecker,
)
from pca_research_agent.planning.evidence_completion_import_decision import (
    EvidenceCompletionImportDecisionError,
    EvidenceCompletionImportDecisionStore,
    EvidenceCompletionImportResearcherDecisionGate,
    completion_import_denied_authority,
)
from pca_research_agent.planning.evidence_projection import EvidencePlanStage
from tests.unit.test_evidence_completion_import import _candidate, _write_canonical
from tests.unit.test_evidence_plan_projection import SOURCE_TASK, _complete_request

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceCompletionImportResearcherDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        shutil.copytree(PROJECT_ROOT / "runs" / SOURCE_TASK, self.root / SOURCE_TASK)
        self.request = _complete_request()
        candidate = _candidate(
            self.root,
            self.request,
            EvidencePlanStage.RELEVANCE,
        )
        result = EvidenceCompletionImportDeterministicChecker(self.root).prepare(
            request=self.request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=str(
                candidate["completion_import_candidate_id"]
            ),
            candidate_sha256=str(candidate["candidate_sha256"]),
        )
        self.check = result["completion_import_check"]
        self.check_id = str(self.check["completion_import_check_id"])

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_approve_persists_one_closed_current_decision_idempotently(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        result = gate.decide(**self._decision_arguments())
        decision = result["completion_import_researcher_decision"]

        self.assertEqual(result["status"], "RESEARCHER_APPROVED_EXACT_CHECK")
        self.assertEqual(decision["action"], "APPROVE")
        self.assertEqual(decision["researcher_decision_status"], "APPROVED")
        self.assertEqual(decision["completion_import_check_id"], self.check_id)
        self.assertEqual(
            decision["check_identity_sha256"], self.check["check_identity_sha256"]
        )
        self.assertEqual(decision["authority_constraints"], completion_import_denied_authority())
        self.assertFalse(decision["automated_decision"])
        self.assertEqual(
            decision["researcher_identity_assurance"],
            "SELF_DECLARED_UNVERIFIED",
        )
        self.assertTrue(decision["current_state_revalidated"])
        self.assertEqual(
            result["next_action"],
            "EVIDENCE_AWARE_COMPLETION_CONTRACT_NOT_IMPLEMENTED",
        )
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())
        self.assertFalse(
            (self.root / SOURCE_TASK / "work_node_completions").exists()
        )

        directory = (
            self.root
            / SOURCE_TASK
            / "completion_import_decisions"
            / self.check_id
        )
        self.assertEqual(
            {item.name for item in directory.iterdir()},
            {"completion_import_researcher_decision.json", "artifact_index.json"},
        )
        before = _tree_snapshot(directory)
        repeated = gate.decide(**self._decision_arguments())
        self.assertEqual(result, repeated)
        self.assertEqual(before, _tree_snapshot(directory))
        self.assertEqual(
            gate.load_current(
                request=self.request,
                stage=EvidencePlanStage.RELEVANCE,
                completion_import_check_id=self.check_id,
            )["decision"],
            decision,
        )

    def test_reject_is_final_for_exact_check_and_grants_no_authority(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        arguments = self._decision_arguments()
        arguments["action"] = "REJECT"
        arguments["decision_reason"] = "The exact import is not acceptable for this use."
        result = gate.decide(**arguments)
        decision = result["completion_import_researcher_decision"]
        self.assertEqual(result["status"], "RESEARCHER_REJECTED_EXACT_CHECK")
        self.assertEqual(decision["researcher_decision_status"], "REJECTED")
        self.assertEqual(
            result["next_action"],
            "NEW_CURRENT_CHECK_AND_RESEARCHER_DECISION_REQUIRED",
        )
        self.assertEqual(decision["authority_constraints"], completion_import_denied_authority())

        with self.assertRaisesRegex(
            EvidenceCompletionImportDecisionError,
            "already has a different final decision",
        ):
            gate.decide(**self._decision_arguments())

    def test_invalid_human_input_or_foreign_check_fails_before_decision_lock(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        decision_lock = self.root / SOURCE_TASK / ".completion_import_decisions.lock"
        decision_root = self.root / SOURCE_TASK / "completion_import_decisions"

        for field, value, message in (
            ("action", "MAYBE", "APPROVE or REJECT"),
            ("researcher_id", "codex", "Automated actor"),
            ("researcher_id", "claude-code", "Automated actor"),
            ("researcher_id", "gpt-5", "Automated actor"),
            ("decision_reason", "", "reason is required"),
            (
                "confirms_scientific_truth_not_assessed",
                False,
                "requires every exact-source",
            ),
        ):
            with self.subTest(field=field):
                arguments = self._decision_arguments()
                arguments[field] = value
                with self.assertRaisesRegex(
                    EvidenceCompletionImportDecisionError,
                    message,
                ):
                    gate.decide(**arguments)
                self.assertFalse(decision_lock.exists())
                self.assertFalse(decision_root.exists())

        arguments = self._decision_arguments()
        arguments["completion_import_check_id"] = (
            "completion_import_check_1111111111111111"
        )
        with self.assertRaisesRegex(
            EvidenceCompletionImportDecisionError,
            "Cannot verify exact current",
        ):
            gate.decide(**arguments)
        self.assertFalse(decision_lock.exists())
        self.assertFalse(decision_root.exists())

    def test_current_loader_rejects_evidence_terminal_drift(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        gate.decide(**self._decision_arguments())
        manifest_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / str(self.request.relevance_workflow_id)
            / "final"
            / str(self.request.relevance_screening_id)
            / "relevance_screening_manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "BLOCKED"
        _write_canonical(manifest_path, manifest)
        with self.assertRaisesRegex(
            EvidenceCompletionImportDecisionError,
            "current Evidence state",
        ):
            gate.load_current(
                request=self.request,
                stage=EvidencePlanStage.RELEVANCE,
                completion_import_check_id=self.check_id,
            )

    def test_schema_identity_index_and_closed_file_set_fail_closed(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        result = gate.decide(**self._decision_arguments())
        decision = result["completion_import_researcher_decision"]
        schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "evidence_completion_import_researcher_decision.schema.json"
            ).read_text(encoding="utf-8")
        )
        jsonschema.validate(decision, schema)
        store = EvidenceCompletionImportDecisionStore(self.root)
        directory = (
            self.root
            / SOURCE_TASK
            / "completion_import_decisions"
            / self.check_id
        )
        decision_path = directory / "completion_import_researcher_decision.json"
        index_path = directory / "artifact_index.json"

        changed = json.loads(decision_path.read_text(encoding="utf-8"))
        changed["authority_constraints"]["can_release_dependents"] = True
        changed_content = _write_canonical(decision_path, changed)
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["files"][0]["sha256"] = hashlib.sha256(changed_content).hexdigest()
        index["files"][0]["byte_size"] = len(changed_content)
        _write_canonical(index_path, index)
        with self.assertRaisesRegex(
            EvidenceCompletionImportDecisionError,
            "failed schema validation",
        ):
            store.load_current(
                request=self.request,
                stage=EvidencePlanStage.RELEVANCE,
                completion_import_check_id=self.check_id,
            )

        _write_canonical(decision_path, decision)
        _write_canonical(index_path, result["artifact_index"])
        unexpected = directory / "unexpected.json"
        unexpected.write_text("{}\n", encoding="utf-8")
        unexpected.chmod(0o600)
        with self.assertRaisesRegex(
            EvidenceCompletionImportDecisionError,
            "unexpected file set",
        ):
            store.load_current(
                request=self.request,
                stage=EvidencePlanStage.RELEVANCE,
                completion_import_check_id=self.check_id,
            )

    def test_credential_value_is_not_persisted(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        arguments = self._decision_arguments()
        arguments["decision_reason"] = "fixture-secret-value"
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "fixture-secret-value"}),
            self.assertRaisesRegex(
                EvidenceCompletionImportDecisionError,
                "configured credential value",
            ),
        ):
            gate.decide(**arguments)
        self.assertFalse(
            (self.root / SOURCE_TASK / "completion_import_decisions").exists()
        )

    def test_under_lock_current_revalidation_fails_closed(self) -> None:
        current_bundle = EvidenceCompletionImportCheckStore(self.root).load_current(
            request=self.request,
            stage=EvidencePlanStage.RELEVANCE,
            check_id=self.check_id,
        )
        with patch.object(
            EvidenceCompletionImportCheckStore,
            "load_current",
            side_effect=[
                current_bundle,
                EvidenceCompletionImportCheckError("simulated under-lock drift"),
            ],
        ), self.assertRaisesRegex(
            EvidenceCompletionImportDecisionError,
            "Cannot verify exact current",
        ):
            EvidenceCompletionImportResearcherDecisionGate(self.root).decide(
                **self._decision_arguments()
            )
        self.assertFalse(
            (self.root / SOURCE_TASK / "completion_import_decisions").exists()
        )

    def test_decision_bundle_symlink_is_rejected_as_path_tampering(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        gate.decide(**self._decision_arguments())
        decisions_root = self.root / SOURCE_TASK / "completion_import_decisions"
        moved = decisions_root.parent / "moved_completion_import_decisions"
        decisions_root.rename(moved)
        decisions_root.symlink_to(moved, target_is_directory=True)
        with self.assertRaisesRegex(
            EvidenceCompletionImportDecisionError,
            "contains a symlink",
        ):
            gate.load_current(
                request=self.request,
                stage=EvidencePlanStage.RELEVANCE,
                completion_import_check_id=self.check_id,
            )

    def test_changed_researcher_or_reason_cannot_replace_final_decision(self) -> None:
        gate = EvidenceCompletionImportResearcherDecisionGate(self.root)
        gate.decide(**self._decision_arguments())
        directory = (
            self.root
            / SOURCE_TASK
            / "completion_import_decisions"
            / self.check_id
        )
        before = _tree_snapshot(directory)
        for field, value in (
            ("researcher_id", "second.researcher@example.org"),
            ("decision_reason", "A different reason cannot replace the final decision."),
        ):
            with self.subTest(field=field):
                arguments = self._decision_arguments()
                arguments[field] = value
                with self.assertRaisesRegex(
                    EvidenceCompletionImportDecisionError,
                    "already has a different final decision",
                ):
                    gate.decide(**arguments)
                self.assertEqual(before, _tree_snapshot(directory))

    def test_concurrent_identical_decisions_write_one_bundle(self) -> None:
        def decide() -> str:
            result = EvidenceCompletionImportResearcherDecisionGate(self.root).decide(
                **self._decision_arguments()
            )
            return str(
                result["completion_import_researcher_decision"][
                    "completion_import_researcher_decision_id"
                ]
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            decision_ids = list(executor.map(lambda _: decide(), range(16)))
        self.assertEqual(len(set(decision_ids)), 1)
        root = self.root / SOURCE_TASK / "completion_import_decisions"
        self.assertEqual([item.name for item in root.iterdir()], [self.check_id])

    def test_store_accepts_no_caller_supplied_check_or_decision_payload(self) -> None:
        store = EvidenceCompletionImportDecisionStore(self.root)
        self.assertFalse(hasattr(store, "persist"))
        self.assertFalse(hasattr(store, "load"))

    def _decision_arguments(self) -> dict[str, object]:
        return {
            "request": self.request,
            "stage": EvidencePlanStage.RELEVANCE,
            "completion_import_check_id": self.check_id,
            "action": "APPROVE",
            "researcher_id": "researcher@example.org",
            "decision_reason": "The exact checked Evidence terminal may enter contract design.",
            "reviewed_exact_deterministic_check": True,
            "reviewed_exact_candidate_and_work_unit_binding": True,
            "confirms_current_state_revalidation_required": True,
            "confirms_scientific_truth_not_assessed": True,
            "confirms_no_completion_or_dependent_release": True,
        }


def _tree_snapshot(root: Path) -> tuple[tuple[str, bytes, int], ...]:
    return tuple(
        (
            path.relative_to(root).as_posix(),
            path.read_bytes(),
            path.stat().st_mode & 0o777,
        )
        for path in sorted(root.rglob("*"))
        if path.is_file()
    )
