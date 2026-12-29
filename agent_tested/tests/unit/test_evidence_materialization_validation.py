from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.evidence_materialization_validation import (
    EvidenceMaterializationValidationError,
    EvidenceMaterializationValidationRequest,
    EvidenceMaterializationValidationStore,
    EvidenceMaterializationValidator,
    _MaterializationLock,
)
from tests.fixtures.legacy_evidence_registry import (
    legacy_evidence_registry,  # noqa: F401 -- registered by pytest for this module only
)
from tests.unit.test_evidence_plan_scientific_review import SOURCE_TASK

PROJECT_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.usefixtures("legacy_evidence_registry")
SPOP_PLAN_ID = "plan_03832656d638bed6"
MCSPC_PLAN_ID = "plan_838f53d7110c63f9"


def _cross_process_lock_worker(lock_path: str, sentinel_path: str, queue: object) -> None:
    sentinel = Path(sentinel_path)
    with _MaterializationLock(Path(lock_path)):
        overlap = sentinel.exists()
        sentinel.write_text(str(os.getpid()), encoding="utf-8")
        time.sleep(0.1)
        sentinel.unlink()
    queue.put(not overlap)  # type: ignore[attr-defined]


class EvidenceMaterializationValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        shutil.copytree(PROJECT_ROOT / "runs" / SOURCE_TASK, self.root / SOURCE_TASK)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _request(
        self,
        *,
        plan_id: str = SPOP_PLAN_ID,
        node_index: int = 0,
    ) -> EvidenceMaterializationValidationRequest:
        plan_path = self.root / SOURCE_TASK / "plans" / plan_id / "research_plan_graph.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        node = plan["nodes"][node_index]
        stage = node["source_work_unit_binding"]["stage"]
        references = plan["evidence_plan_authorization"]["persistence_request"][
            "candidate_request"
        ]["decision_references"]
        decision_id = next(
            item["completion_import_researcher_decision_id"]
            for item in references
            if item["stage"] == stage
        )
        return EvidenceMaterializationValidationRequest(
            task_id=SOURCE_TASK,
            plan_id=plan_id,
            work_node_id=node["work_node_id"],
            completion_import_researcher_decision_id=decision_id,
        )

    def test_root_candidate_passes_source_checks_but_keeps_authority_closed(self) -> None:
        candidate = EvidenceMaterializationValidator(self.root).compile(self._request())
        self.assertEqual(
            candidate["status"],
            "BLOCKED_BEFORE_MATERIALIZATION_AUTHORIZATION",
        )
        self.assertEqual(
            candidate["reason_codes"],
            ["IDENTITY_ASSURANCE_POLICY_NOT_CONFIGURED"],
        )
        self.assertEqual(len(candidate["checks"]), 12)
        self.assertEqual(
            {item["status"] for item in candidate["checks"]},
            {"PASS"},
        )
        self.assertIn(
            "IDENTITY_ASSURANCE_POLICY_NOT_CONFIGURED_CONFIRMED",
            {item["check"] for item in candidate["checks"]},
        )
        self.assertEqual(set(candidate["authority"].values()), {False})
        self.assertEqual(
            candidate["dependency_validation"]["status"],
            "ROOT_NODE_HAS_NO_DEPENDENCIES",
        )

    def test_downstream_candidate_reports_dependency_and_identity_policy_blocks(self) -> None:
        candidate = EvidenceMaterializationValidator(self.root).compile(self._request(node_index=1))
        self.assertEqual(
            candidate["reason_codes"],
            [
                "DEPENDENCY_COMPLETION_REQUIRED",
                "IDENTITY_ASSURANCE_POLICY_NOT_CONFIGURED",
            ],
        )
        self.assertEqual(
            len(candidate["dependency_validation"]["required_work_node_ids"]),
            1,
        )
        self.assertEqual(
            candidate["dependency_validation"]["completed_work_node_ids"],
            [],
        )

    def test_cross_plan_work_node_and_wrong_decision_fail_closed(self) -> None:
        spop = self._request()
        # The two branches intentionally share question-level WorkNode identities.
        # Use a claim-specific node so this is a real cross-Plan substitution.
        mcspc = self._request(plan_id=MCSPC_PLAN_ID, node_index=3)
        with self.assertRaisesRegex(
            EvidenceMaterializationValidationError,
            "TARGET_WORK_NODE_NOT_FOUND",
        ):
            EvidenceMaterializationValidator(self.root).compile(
                EvidenceMaterializationValidationRequest(
                    task_id=SOURCE_TASK,
                    plan_id=spop.plan_id,
                    work_node_id=mcspc.work_node_id,
                    completion_import_researcher_decision_id=(
                        mcspc.completion_import_researcher_decision_id
                    ),
                )
            )
        with self.assertRaisesRegex(
            EvidenceMaterializationValidationError,
            "COMPLETION_DECISION_MISMATCH",
        ):
            EvidenceMaterializationValidator(self.root).compile(
                EvidenceMaterializationValidationRequest(
                    task_id=SOURCE_TASK,
                    plan_id=spop.plan_id,
                    work_node_id=spop.work_node_id,
                    completion_import_researcher_decision_id=(
                        mcspc.completion_import_researcher_decision_id
                    ),
                )
            )

    def test_shared_question_node_is_still_bound_to_its_exact_plan(self) -> None:
        spop_request = self._request()
        mcspc_request = self._request(plan_id=MCSPC_PLAN_ID)
        self.assertEqual(spop_request.work_node_id, mcspc_request.work_node_id)
        self.assertEqual(
            spop_request.completion_import_researcher_decision_id,
            mcspc_request.completion_import_researcher_decision_id,
        )
        validator = EvidenceMaterializationValidator(self.root)
        spop = validator.compile(spop_request)
        mcspc = validator.compile(mcspc_request)
        self.assertNotEqual(
            spop["materialization_validation_id"],
            mcspc["materialization_validation_id"],
        )
        self.assertEqual(spop["plan_binding"]["plan_id"], SPOP_PLAN_ID)
        self.assertEqual(mcspc["plan_binding"]["plan_id"], MCSPC_PLAN_ID)

    def test_executable_plan_and_materialized_node_fail_closed(self) -> None:
        request = self._request()
        validator = EvidenceMaterializationValidator(self.root)
        plan, artifact = validator._plans.load_with_artifact(
            task_id=request.task_id,
            plan_id=request.plan_id,
        )
        with (
            patch.object(
                validator._plans,
                "load_with_artifact",
                return_value=(replace(plan, can_execute=True), artifact),
            ),
            self.assertRaisesRegex(
                EvidenceMaterializationValidationError,
                "TARGET_PLAN_NOT_NON_EXECUTABLE_V5",
            ),
        ):
            validator.compile(request)

        altered_node = replace(plan.nodes[0], runtime_status="COMPLETED")
        with (
            patch.object(
                validator._plans,
                "load_with_artifact",
                return_value=(replace(plan, nodes=(altered_node, *plan.nodes[1:])), artifact),
            ),
            self.assertRaisesRegex(
                EvidenceMaterializationValidationError,
                "TARGET_WORK_NODE_NOT_EVIDENCE_IMPORT",
            ),
        ):
            validator.compile(request)

    def test_persist_is_idempotent_current_and_creates_no_runtime_state(self) -> None:
        store = EvidenceMaterializationValidationStore(self.root)
        request = self._request()
        first = store.persist(request)
        second = store.persist(request)
        candidate = first["validation_candidate"]
        self.assertEqual(second["validation_candidate"], candidate)
        current = store.load_current(
            task_id=SOURCE_TASK,
            materialization_validation_id=candidate["materialization_validation_id"],
        )
        self.assertEqual(current["validation_candidate"], candidate)
        self.assertEqual(
            set(current["authority"].values()),
            {False},
        )
        self.assertFalse((self.root / SOURCE_TASK / "plan_events").exists())
        self.assertFalse((self.root / SOURCE_TASK / "analyses").exists())
        self.assertFalse((self.root / SOURCE_TASK / "task_completion").exists())

    def test_current_source_tamper_invalidates_persisted_validation(self) -> None:
        store = EvidenceMaterializationValidationStore(self.root)
        request = self._request()
        persisted = store.persist(request)
        validation_id = persisted["validation_candidate"]["materialization_validation_id"]
        check_id = persisted["validation_candidate"]["evidence_authority_binding"][
            "completion_import_check_id"
        ]
        decision_path = (
            self.root
            / SOURCE_TASK
            / "completion_import_decisions"
            / check_id
            / "completion_import_researcher_decision.json"
        )
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        decision["decision_reason"] = "tampered"
        decision_path.write_text(
            json.dumps(decision, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.chmod(decision_path, 0o600)
        with self.assertRaises(EvidenceMaterializationValidationError):
            store.load_current(
                task_id=SOURCE_TASK,
                materialization_validation_id=validation_id,
            )

    def test_non_private_candidate_and_symlink_bundle_fail_closed(self) -> None:
        store = EvidenceMaterializationValidationStore(self.root)
        request = self._request()
        persisted = store.persist(request)
        validation_id = persisted["validation_candidate"]["materialization_validation_id"]
        target = (
            self.root
            / SOURCE_TASK
            / "evidence_completion_materialization_validations"
            / validation_id
        )
        candidate_path = target / "evidence_completion_materialization_validation.json"
        os.chmod(candidate_path, 0o644)
        with self.assertRaises(EvidenceMaterializationValidationError):
            store.load_current(
                task_id=SOURCE_TASK,
                materialization_validation_id=validation_id,
            )

        os.chmod(candidate_path, 0o600)
        original = self.root.parent / "candidate.original.json"
        candidate_path.rename(original)
        candidate_path.symlink_to(original)
        with self.assertRaises(EvidenceMaterializationValidationError):
            store.load_current(
                task_id=SOURCE_TASK,
                materialization_validation_id=validation_id,
            )

    def test_non_private_directory_and_hard_link_fail_closed(self) -> None:
        store = EvidenceMaterializationValidationStore(self.root)
        persisted = store.persist(self._request())
        validation_id = persisted["validation_candidate"]["materialization_validation_id"]
        target = (
            self.root
            / SOURCE_TASK
            / "evidence_completion_materialization_validations"
            / validation_id
        )
        os.chmod(target, 0o755)
        with self.assertRaisesRegex(
            EvidenceMaterializationValidationError,
            "directory is unsafe",
        ):
            store.load_current(
                task_id=SOURCE_TASK,
                materialization_validation_id=validation_id,
            )

        os.chmod(target, 0o700)
        candidate_path = target / "evidence_completion_materialization_validation.json"
        os.link(candidate_path, self.root.parent / "candidate.hardlink.json")
        with self.assertRaisesRegex(
            EvidenceMaterializationValidationError,
            "file is unsafe",
        ):
            store.load_current(
                task_id=SOURCE_TASK,
                materialization_validation_id=validation_id,
            )

    def test_bundle_transplant_between_tasks_fails_exact_task_binding(self) -> None:
        store = EvidenceMaterializationValidationStore(self.root)
        persisted = store.persist(self._request())
        validation_id = persisted["validation_candidate"]["materialization_validation_id"]
        source = (
            self.root
            / SOURCE_TASK
            / "evidence_completion_materialization_validations"
            / validation_id
        )
        other_task = "transplanted-task"
        other_parent = self.root / other_task / "evidence_completion_materialization_validations"
        other_parent.mkdir(parents=True, mode=0o700)
        os.chmod(self.root / other_task, 0o700)
        os.chmod(other_parent, 0o700)
        target = other_parent / validation_id
        shutil.copytree(source, target)
        os.chmod(target, 0o700)
        index_path = target / "artifact_index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        candidate_path = target / "evidence_completion_materialization_validation.json"
        candidate_content = candidate_path.read_bytes()
        index["task_id"] = other_task
        index["files"][0].update(
            {
                "relative_path": candidate_path.relative_to(self.root).as_posix(),
                "sha256": hashlib.sha256(candidate_content).hexdigest(),
                "byte_size": len(candidate_content),
            }
        )
        index_path.write_text(
            json.dumps(index, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.chmod(index_path, 0o600)
        with self.assertRaisesRegex(
            EvidenceMaterializationValidationError,
            "differs from current sources",
        ):
            store.load_current(
                task_id=other_task,
                materialization_validation_id=validation_id,
            )

    def test_prepare_rejects_configured_credential_value_in_candidate(self) -> None:
        store = EvidenceMaterializationValidationStore(self.root)
        plan_path = (
            self.root
            / SOURCE_TASK
            / "plans"
            / SPOP_PLAN_ID
            / "research_plan_graph.json"
        )
        plan_artifact_sha256 = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": plan_artifact_sha256}),
            self.assertRaisesRegex(
                EvidenceMaterializationValidationError,
                "sensitive content",
            ),
        ):
            store.prepare(self._request())

    def test_concurrent_identical_persistence_converges(self) -> None:
        store = EvidenceMaterializationValidationStore(self.root)
        request = self._request()
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: store.persist(request), range(2)))
        candidates = [item["validation_candidate"] for item in results]
        self.assertEqual(candidates[0], candidates[1])
        validation_id = candidates[0]["materialization_validation_id"]
        target = (
            self.root
            / SOURCE_TASK
            / "evidence_completion_materialization_validations"
            / validation_id
        )
        self.assertEqual(len(list(target.iterdir())), 2)

    def test_lock_serializes_separate_processes(self) -> None:
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        lock_path = self.root / SOURCE_TASK / ".cross_process_validation.lock"
        sentinel_path = self.root / SOURCE_TASK / ".critical_section"
        processes = [
            context.Process(
                target=_cross_process_lock_worker,
                args=(str(lock_path), str(sentinel_path), queue),
            )
            for _ in range(2)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=10)
            self.assertEqual(process.exitcode, 0)
        self.assertEqual([queue.get(timeout=2) for _ in processes], [True, True])

    def test_host_surface_prepares_persists_and_replays_closed_authority(self) -> None:
        request = self._request()
        arguments = (
            request.task_id,
            request.plan_id,
            request.work_node_id,
            request.completion_import_researcher_decision_id,
        )
        with patch("pca_research_agent.host_bridge._runs_root", return_value=self.root):
            prepared = (
                CodexHostBridge.prepare_evidence_completion_materialization_validation(
                    *arguments
                )
            )
            persisted = (
                CodexHostBridge.persist_evidence_completion_materialization_validation(
                    *arguments
                )
            )
            validation_id = persisted["validation_candidate"][
                "materialization_validation_id"
            ]
            current = (
                CodexHostBridge.get_current_evidence_completion_materialization_validation(
                    request.task_id,
                    validation_id,
                )
            )
        self.assertEqual(
            prepared["validation_candidate"],
            persisted["validation_candidate"],
        )
        self.assertEqual(
            persisted["validation_candidate"],
            current["validation_candidate"],
        )
        self.assertFalse(
            current["authority"]["can_materialize_work_node_completion"]
        )


if __name__ == "__main__":
    unittest.main()
