from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from unittest.mock import patch

import jsonschema

from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.planning.models import ReplanTrigger, derive_revision_plan_id
from pca_research_agent.planning.replanner import ReplanRequest, ResearchPlanReplanner
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.task_completion.coverage import (
    _SENSITIVE_FIELD_NAMES,
    ExecutionCoverageEpochCapture,
    ExecutionCoverageEpochError,
    ExecutionCoverageEpochRecoveryRequiredError,
    ExecutionCoverageEpochStaleError,
    ExecutionCoverageEpochStore,
    _artifact_index,
    _artifact_reference,
    _canonical_json_bytes,
    _epoch_id,
    _event_snapshot_reference,
    _reject_credentials,
)
from tests.unit.test_claim_ledger import _entry as _ledger_entry
from tests.unit.test_cross_source_inference_admission import SOURCE_TASK
from tests.unit.test_delivery_scope_versioning import _approved_parent
from tests.unit.test_inference_hypothesis_report_consumption import _advance_ledger
from tests.unit.test_integrated_research_report_assembly import _approved_e2l
from tests.unit.test_integrated_research_report_assembly import _complete as _complete_e2m
from tests.unit.test_integrated_research_report_assembly import _prepared as _prepared_e2m
from tests.unit.test_plan_completion_inheritance import (
    _complete_source,
    _fresh_candidate,
    _revise,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXED_NOW = datetime(2030, 1, 1, 0, 0, tzinfo=UTC)
FIXED_NOW_PLUS_ONE = (FIXED_NOW + timedelta(minutes=1)).isoformat()
FIXED_NOW_PLUS_TWO = (FIXED_NOW + timedelta(minutes=2)).isoformat()


def _write_direct_epoch_bundle(
    root: Path,
    epoch: dict[str, object],
    snapshot_contents: dict[str, bytes],
) -> str:
    epoch["coverage_epoch_id"] = ""
    epoch_id = _epoch_id(epoch)
    epoch["coverage_epoch_id"] = epoch_id
    lineage = epoch["plan_lineage"]
    assert isinstance(lineage, list)
    for row in lineage:
        assert isinstance(row, dict)
        plan_id = str(row["plan_id"])
        row["event_log_snapshot_artifact"] = _event_snapshot_reference(
            task_id=str(epoch["task_id"]),
            epoch_id=epoch_id,
            lineage_position=int(row["lineage_position"]),
            plan_id=plan_id,
            content=snapshot_contents[plan_id],
        )
    directory = root / str(epoch["task_id"]) / "task_completion" / "coverage_epochs" / epoch_id
    directory.mkdir(parents=True, mode=0o700)
    os.chmod(directory, 0o700)
    for row in lineage:
        assert isinstance(row, dict)
        plan_id = str(row["plan_id"])
        reference = row["event_log_snapshot_artifact"]
        assert isinstance(reference, dict)
        path = root / str(reference["relative_path"])
        path.parent.mkdir(parents=True, mode=0o700)
        os.chmod(path.parent, 0o700)
        path.write_bytes(snapshot_contents[plan_id])
        os.chmod(path, 0o600)
    epoch_path = directory / "research_task_execution_coverage_epoch.json"
    epoch_content = _canonical_json_bytes(epoch)
    epoch_path.write_bytes(epoch_content)
    os.chmod(epoch_path, 0o600)
    epoch_reference = _artifact_reference(
        artifact_type="research_task_execution_coverage_epoch",
        relative_path=epoch_path.relative_to(root).as_posix(),
        content=epoch_content,
        media_type="application/json",
    )
    snapshots = [row["event_log_snapshot_artifact"] for row in lineage if isinstance(row, dict)]
    index = _artifact_index(epoch, snapshots, epoch_reference)
    index_path = directory / "artifact_index.json"
    index_path.write_bytes(_canonical_json_bytes(index))
    os.chmod(index_path, 0o600)
    return epoch_id


class ExecutionCoverageEpochTests(unittest.TestCase):
    def test_contract_bound_completed_root_captures_closed_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-root",
                bind_contract=True,
            )

            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )

            epoch = bundle.epoch
            self.assertEqual(epoch["root_plan_id"], plan.plan_id)
            self.assertEqual(epoch["head_plan_id"], plan.plan_id)
            self.assertEqual(epoch["head_delivery_scope_alignment"], "EXACT_EVENT_BINDING")
            self.assertEqual(len(epoch["plan_lineage"]), 1)
            history = epoch["plan_lineage"][0]
            self.assertEqual(history["runtime_status"], "COMPLETED")
            self.assertEqual(history["event_count"], 3)
            self.assertEqual(history["work_nodes"][0]["runtime_status"], "COMPLETED")
            self.assertIsNone(epoch["claim_ledger_artifact"])
            self.assertIsNone(epoch["e2m_source"])
            self.assertTrue(epoch["permissions"]["can_build_execution_coverage_matrix"])
            self.assertFalse(epoch["permissions"]["can_mark_research_task_complete"])
            self.assertEqual(
                bundle.artifact_index["credential_scan"]["rejected_field_names"],
                sorted(_SENSITIVE_FIELD_NAMES),
            )

            with patch.object(
                ResearchPlanStore,
                "lineage_lock",
                side_effect=AssertionError("read-only verification requested an exclusive lock"),
            ):
                loaded = ExecutionCoverageEpochStore(root).load(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )
                self.assertEqual(loaded.epoch, epoch)
                self.assertEqual(
                    ExecutionCoverageEpochStore(root)
                    .verify_current(
                        task_id=plan.task_id,
                        coverage_epoch_id=bundle.coverage_epoch_id,
                    )
                    .epoch,
                    epoch,
                )
            repeated = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            self.assertEqual(repeated.coverage_epoch_id, bundle.coverage_epoch_id)
            self.assertEqual(repeated.epoch, bundle.epoch)
            schema = json.loads(
                (
                    PROJECT_ROOT / "schemas" / "research_task_execution_coverage_epoch.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.Draft202012Validator.check_schema(schema)
            jsonschema.Draft202012Validator(schema).validate(epoch)

            lineage_lock = root / plan.task_id / "plans" / ".lineage.lock"
            lineage_lock.unlink()
            before = tuple(root.rglob("*"))
            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "exact approved delivery scope",
            ):
                ExecutionCoverageEpochStore(root).verify_current(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )
            self.assertEqual(tuple(root.rglob("*")), before)
            self.assertFalse(lineage_lock.exists())

    def test_revised_head_captures_inherited_completion_and_empty_local_log(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-inherited",
                bind_contract=True,
            )
            head = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )

            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=source.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            epoch = bundle.epoch

            with patch.object(
                ResearchPlanStore,
                "lineage_lock",
                side_effect=AssertionError("read-only verification requested an exclusive lock"),
            ):
                store = ExecutionCoverageEpochStore(root)
                self.assertEqual(
                    store.load(
                        task_id=source.task_id,
                        coverage_epoch_id=bundle.coverage_epoch_id,
                    ).epoch,
                    epoch,
                )
                self.assertEqual(
                    store.verify_current(
                        task_id=source.task_id,
                        coverage_epoch_id=bundle.coverage_epoch_id,
                    ).epoch,
                    epoch,
                )

            self.assertEqual(epoch["head_plan_id"], head.plan_id)
            self.assertEqual(epoch["head_delivery_scope_alignment"], "EXACT_PLAN_IDENTITY")
            self.assertEqual(len(epoch["plan_lineage"]), 2)
            head_history = epoch["plan_lineage"][-1]
            self.assertEqual(head_history["event_count"], 0)
            self.assertEqual(head_history["source_event_log_byte_size"], 0)
            self.assertEqual(
                head_history["event_log_snapshot_artifact"]["byte_size"],
                0,
            )
            node = head_history["work_nodes"][0]
            self.assertTrue(node["inherited_completion"])
            self.assertEqual(node["attempt_count"], 0)
            self.assertEqual(node["completion_source_plan_id"], source.plan_id)

    def test_new_plan_head_makes_epoch_stale_without_rewriting_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-stale-head",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=source.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )

            historical = ExecutionCoverageEpochStore(root).load(
                task_id=source.task_id,
                coverage_epoch_id=bundle.coverage_epoch_id,
            )
            self.assertEqual(historical.epoch["head_plan_id"], source.plan_id)
            with self.assertRaisesRegex(
                ExecutionCoverageEpochStaleError,
                "head or lineage changed",
            ):
                ExecutionCoverageEpochStore(root).verify_current(
                    task_id=source.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )

    def test_new_event_makes_empty_epoch_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, contract, _, plan, _, _ = _approved_parent(
                root,
                "coverage-epoch-stale-event",
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )

            ExecutionCoverageEpochStore(root).load(
                task_id=plan.task_id,
                coverage_epoch_id=bundle.coverage_epoch_id,
            )
            with self.assertRaisesRegex(
                ExecutionCoverageEpochStaleError,
                "event history changed",
            ):
                ExecutionCoverageEpochStore(root).verify_current(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )

    def test_source_event_prefix_rewrite_invalidates_historical_epoch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-source-rewrite",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            event_log = root / plan.task_id / "plans" / plan.plan_id / "execution" / "events.jsonl"
            content = bytearray(event_log.read_bytes())
            content[0] = ord("[")
            event_log.write_bytes(bytes(content))

            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "approved delivery scope|history was rewritten",
            ):
                ExecutionCoverageEpochStore(root).load(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )

    def test_event_snapshot_tamper_invalidates_closed_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-snapshot-tamper",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            snapshot = (
                root
                / bundle.epoch["plan_lineage"][0]["event_log_snapshot_artifact"]["relative_path"]
            )
            snapshot.write_bytes(snapshot.read_bytes() + b"{}\n")

            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "integrity failed",
            ):
                ExecutionCoverageEpochStore(root).load(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )

    def test_e2m_identity_must_be_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-e2m-pair",
                bind_contract=True,
            )
            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "supplied together",
            ):
                ExecutionCoverageEpochCapture(root).capture(
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                    e2m_workflow_id=("integrated_research_report_assembly_0000000000000000"),
                )

    def test_forked_plan_series_is_rejected_without_selecting_a_head(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-fork",
                bind_contract=True,
            )
            first = ResearchPlanReplanner(root).revise(
                request=ReplanRequest(
                    task_id=source.task_id,
                    source_plan_id=source.plan_id,
                    trigger=ReplanTrigger.USER_CHANGE,
                    reason="Create the first child.",
                    requested_by="fork-test",
                ),
                candidate_plan=_fresh_candidate(source),
            )
            second = replace(
                first,
                plan_id="",
                replan_reason="Create a competing second child.",
                global_stop_conditions=(
                    *source.global_stop_conditions,
                    "Stop for a different fork condition.",
                ),
            )
            second = replace(second, plan_id=derive_revision_plan_id(second))
            ResearchPlanStore(root).persist(second)

            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "forked",
            ):
                ExecutionCoverageEpochCapture(root).capture(
                    task_id=source.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )

    def test_public_store_rejects_forged_plan_reference_before_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-prewrite-gate",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            forged = json.loads(json.dumps(bundle.epoch))
            forged["captured_at_utc"] = FIXED_NOW_PLUS_ONE
            forged["plan_lineage"][0]["plan_artifact"]["sha256"] = "0" * 64
            forged["coverage_epoch_id"] = ""
            forged_id = _epoch_id(forged)
            forged["coverage_epoch_id"] = forged_id
            event_content = (
                root
                / bundle.epoch["plan_lineage"][0]["event_log_snapshot_artifact"]["relative_path"]
            ).read_bytes()
            forged["plan_lineage"][0]["event_log_snapshot_artifact"] = _event_snapshot_reference(
                task_id=plan.task_id,
                epoch_id=forged_id,
                lineage_position=1,
                plan_id=plan.plan_id,
                content=event_content,
            )

            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "plan history differs before persistence",
            ):
                ExecutionCoverageEpochStore(root).persist(
                    epoch=forged,
                    event_log_snapshots={plan.plan_id: event_content},
                )
            self.assertFalse(
                (root / plan.task_id / "task_completion" / "coverage_epochs" / forged_id).exists()
            )

    def test_schema_rejection_does_not_create_a_claim_ledger_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with self.assertRaises(ExecutionCoverageEpochError):
                ExecutionCoverageEpochStore(root).persist(
                    epoch={"task_id": "coverage-epoch-invalid"},
                    event_log_snapshots={},
                )
            self.assertFalse((root / "coverage-epoch-invalid" / "claim_ledger").exists())

    def test_credential_like_field_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            ExecutionCoverageEpochError,
            "credential-like field",
        ):
            _reject_credentials(b'{"nested":{"token":"do-not-persist"}}\n')

    def test_epoch_capture_blocks_new_execution_until_snapshot_persists(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, contract, _, plan, _, _ = _approved_parent(
                root,
                "coverage-epoch-lock",
            )
            entered_persist = Event()
            release_persist = Event()
            original_persist = ExecutionCoverageEpochStore.persist

            def blocking_persist(
                store: ExecutionCoverageEpochStore,
                **kwargs: object,
            ):
                entered_persist.set()
                if not release_persist.wait(timeout=10):
                    raise AssertionError("coverage epoch persist was not released")
                return original_persist(store, **kwargs)  # type: ignore[arg-type]

            with (
                patch.object(
                    ExecutionCoverageEpochStore,
                    "persist",
                    new=blocking_persist,
                ),
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                capture = pool.submit(
                    ExecutionCoverageEpochCapture(
                        root,
                        now=lambda: FIXED_NOW,
                    ).capture,
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )
                self.assertTrue(entered_persist.wait(timeout=10))
                writer = pool.submit(
                    PlanExecutionStore(root).start_attempt,
                    plan=plan,
                    work_node_id=plan.nodes[0].work_node_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )
                with self.assertRaises(TimeoutError):
                    writer.result(timeout=0.2)
                release_persist.set()
                captured = capture.result(timeout=15)
                started, _ = writer.result(timeout=15)

            self.assertEqual(captured.epoch["plan_lineage"][0]["event_count"], 0)
            self.assertEqual(started.sequence, 1)
            with self.assertRaises(ExecutionCoverageEpochStaleError):
                ExecutionCoverageEpochStore(root).verify_current(
                    task_id=plan.task_id,
                    coverage_epoch_id=captured.coverage_epoch_id,
                )

    def test_capture_holds_ledger_lock_before_entering_persist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, contract, _, plan, _, _ = _approved_parent(
                root,
                "coverage-epoch-lock-order",
            )
            entered_persist = Event()
            release_persist = Event()
            original_persist = ExecutionCoverageEpochStore.persist

            def blocking_persist(
                store: ExecutionCoverageEpochStore,
                **kwargs: object,
            ):
                entered_persist.set()
                if not release_persist.wait(timeout=10):
                    raise AssertionError("coverage epoch persist was not released")
                return original_persist(store, **kwargs)  # type: ignore[arg-type]

            def acquire_ledger() -> None:
                with ClaimLedgerStore(root).locked_chain(task_id=plan.task_id):
                    return

            with (
                patch.object(
                    ExecutionCoverageEpochStore,
                    "persist",
                    new=blocking_persist,
                ),
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                capture = pool.submit(
                    ExecutionCoverageEpochCapture(
                        root,
                        now=lambda: FIXED_NOW,
                    ).capture,
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )
                self.assertTrue(entered_persist.wait(timeout=10))
                ledger_reader = pool.submit(acquire_ledger)
                with self.assertRaises(TimeoutError):
                    ledger_reader.result(timeout=0.2)
                release_persist.set()
                capture.result(timeout=15)
                ledger_reader.result(timeout=15)

    def test_persist_blocks_ledger_append_until_epoch_is_published(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, contract, _, plan, _, _ = _approved_parent(
                root,
                "coverage-epoch-ledger-publish-lock",
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            content = (
                root
                / bundle.epoch["plan_lineage"][0]["event_log_snapshot_artifact"]["relative_path"]
            ).read_bytes()
            epoch = json.loads(json.dumps(bundle.epoch))
            epoch["captured_at_utc"] = FIXED_NOW_PLUS_ONE
            epoch["coverage_epoch_id"] = ""
            epoch_id = _epoch_id(epoch)
            epoch["coverage_epoch_id"] = epoch_id
            epoch["plan_lineage"][0]["event_log_snapshot_artifact"] = _event_snapshot_reference(
                task_id=plan.task_id,
                epoch_id=epoch_id,
                lineage_position=1,
                plan_id=plan.plan_id,
                content=content,
            )
            entered_locked_persist = Event()
            release_locked_persist = Event()
            original_locked_persist = ExecutionCoverageEpochStore._persist_locked

            def blocking_locked_persist(
                store: ExecutionCoverageEpochStore,
                **kwargs: object,
            ):
                entered_locked_persist.set()
                if not release_locked_persist.wait(timeout=10):
                    raise AssertionError("locked persist was not released")
                return original_locked_persist(store, **kwargs)  # type: ignore[arg-type]

            entry = _ledger_entry("e", FIXED_NOW_PLUS_TWO)
            entry["task_id"] = plan.task_id
            with (
                patch.object(
                    ExecutionCoverageEpochStore,
                    "_persist_locked",
                    new=blocking_locked_persist,
                ),
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                persisting = pool.submit(
                    ExecutionCoverageEpochStore(root).persist,
                    epoch=epoch,
                    event_log_snapshots={plan.plan_id: content},
                )
                self.assertTrue(entered_locked_persist.wait(timeout=10))
                appending = pool.submit(
                    ClaimLedgerStore(root).append,
                    task_id=plan.task_id,
                    entry=entry,
                )
                with self.assertRaises(TimeoutError):
                    appending.result(timeout=0.2)
                release_locked_persist.set()
                persisted = persisting.result(timeout=15)
                appended, _ = appending.result(timeout=15)

            self.assertEqual(persisted.coverage_epoch_id, epoch_id)
            self.assertEqual(appended["version"], 1)
            ExecutionCoverageEpochStore(root).load(
                task_id=plan.task_id,
                coverage_epoch_id=epoch_id,
            )
            with self.assertRaises(ExecutionCoverageEpochStaleError):
                ExecutionCoverageEpochStore(root).verify_current(
                    task_id=plan.task_id,
                    coverage_epoch_id=epoch_id,
                )

    def test_direct_bundle_cannot_forge_head_scope_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, contract, _, plan, _, _ = _approved_parent(
                root,
                "coverage-epoch-forged-alignment",
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            self.assertEqual(
                bundle.epoch["head_delivery_scope_alignment"],
                "UNBOUND_LEGACY_HEAD",
            )
            forged = json.loads(json.dumps(bundle.epoch))
            forged["head_delivery_scope_alignment"] = "EXACT_EVENT_BINDING"
            contents = {
                str(row["plan_id"]): (
                    root / row["event_log_snapshot_artifact"]["relative_path"]
                ).read_bytes()
                for row in bundle.epoch["plan_lineage"]
            }
            forged_id = _write_direct_epoch_bundle(root, forged, contents)

            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "alignment was forged",
            ):
                ExecutionCoverageEpochStore(root).load(
                    task_id=plan.task_id,
                    coverage_epoch_id=forged_id,
                )

    def test_direct_bundle_cannot_lie_about_plan_or_source_event_path(self) -> None:
        for mutation in ("plan_version", "source_event_path"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                contract, plan, _, _ = _complete_source(
                    root,
                    task_id=f"coverage-epoch-forged-{mutation}",
                    bind_contract=True,
                )
                bundle = ExecutionCoverageEpochCapture(
                    root,
                    now=lambda: FIXED_NOW,
                ).capture(
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )
                forged = json.loads(json.dumps(bundle.epoch))
                if mutation == "plan_version":
                    forged["plan_lineage"][0]["plan_version"] = 2
                    forged["head_plan_version"] = 2
                    expected = "lineage row differs"
                else:
                    forged["plan_lineage"][0]["source_event_log_relative_path"] = bundle.epoch[
                        "plan_lineage"
                    ][0]["event_log_snapshot_artifact"]["relative_path"]
                    expected = "source event-log path differs"
                contents = {
                    plan.plan_id: (
                        root
                        / bundle.epoch["plan_lineage"][0]["event_log_snapshot_artifact"][
                            "relative_path"
                        ]
                    ).read_bytes()
                }
                forged_id = _write_direct_epoch_bundle(root, forged, contents)

                with self.assertRaisesRegex(ExecutionCoverageEpochError, expected):
                    ExecutionCoverageEpochStore(root).load(
                        task_id=plan.task_id,
                        coverage_epoch_id=forged_id,
                    )

    def test_historical_load_rejects_a_fork_added_after_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-later-fork",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=source.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            first = ResearchPlanReplanner(root).revise(
                request=ReplanRequest(
                    task_id=source.task_id,
                    source_plan_id=source.plan_id,
                    trigger=ReplanTrigger.USER_CHANGE,
                    reason="Create the first child after capture.",
                    requested_by="fork-load-test",
                ),
                candidate_plan=_fresh_candidate(source),
            )
            second = replace(
                first,
                plan_id="",
                replan_reason="Create a competing child after capture.",
                global_stop_conditions=(
                    *source.global_stop_conditions,
                    "Stop for the competing historical-load fork.",
                ),
            )
            ResearchPlanStore(root).persist(
                replace(second, plan_id=derive_revision_plan_id(second))
            )

            with self.assertRaisesRegex(ExecutionCoverageEpochError, "forked"):
                ExecutionCoverageEpochStore(root).load(
                    task_id=source.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )

    def test_claim_ledger_integrity_failure_is_normalized_as_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, contract, _, plan, _, _ = _approved_parent(
                root,
                "coverage-epoch-ledger-error",
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            versions = root / plan.task_id / "claim_ledger" / "versions"
            versions.mkdir(parents=True)
            (versions / "unexpected").write_text("corrupt", encoding="utf-8")

            with self.assertRaisesRegex(
                ExecutionCoverageEpochStaleError,
                "ClaimLedger can no longer be verified",
            ):
                ExecutionCoverageEpochStore(root).verify_current(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )

    def test_incomplete_published_bundle_requires_explicit_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-recovery",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            snapshot = (
                root
                / bundle.epoch["plan_lineage"][0]["event_log_snapshot_artifact"]["relative_path"]
            )
            snapshot.unlink()

            with self.assertRaisesRegex(
                ExecutionCoverageEpochRecoveryRequiredError,
                "quarantine the exact epoch directory",
            ):
                ExecutionCoverageEpochCapture(
                    root,
                    now=lambda: FIXED_NOW,
                ).capture(
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )

    def test_bundle_forgery_is_not_mislabeled_as_torn_write_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-recovery-triage",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            directory = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_epochs"
                / bundle.coverage_epoch_id
            )
            unexpected = directory / "forged-extra.json"
            unexpected.write_text("{}\n", encoding="utf-8")
            os.chmod(unexpected, 0o600)

            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "unexpected file set",
            ) as raised:
                ExecutionCoverageEpochCapture(
                    root,
                    now=lambda: FIXED_NOW,
                ).capture(
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )
            self.assertNotIsInstance(
                raised.exception,
                ExecutionCoverageEpochRecoveryRequiredError,
            )

    def test_bundle_file_permissions_and_capture_time_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-private",
                bind_contract=True,
            )
            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            index = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_epochs"
                / bundle.coverage_epoch_id
                / "artifact_index.json"
            )
            os.chmod(index, 0o644)
            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "not private",
            ):
                ExecutionCoverageEpochStore(root).load(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-epoch-time",
                bind_contract=True,
            )
            with self.assertRaisesRegex(
                ExecutionCoverageEpochError,
                "capture time precedes",
            ):
                ExecutionCoverageEpochCapture(
                    root,
                    now=lambda: datetime(2020, 1, 1, tzinfo=UTC),
                ).capture(
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract.delivery_scope_contract_id,
                )

    def test_real_e2m_source_binds_exact_ledger_and_detects_later_advance(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root, source_manifest = _approved_e2l(Path(temp_dir))
            workflow, prepared = _prepared_e2m(root, source_manifest)
            terminal, _ = _complete_e2m(workflow, prepared)
            e2m_manifest = terminal["integrated_research_report_manifest"]
            _, contract, _, plan, _, _ = _approved_parent(root, SOURCE_TASK)

            bundle = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
                e2m_workflow_id=str(e2m_manifest["workflow_id"]),
                e2m_assembly_id=str(e2m_manifest["assembly_id"]),
            )

            epoch = bundle.epoch
            self.assertTrue(epoch["e2m_matches_captured_ledger"])
            self.assertEqual(
                epoch["e2m_source"]["source_ledger_artifact"],
                epoch["claim_ledger_artifact"],
            )
            self.assertEqual(
                {item["record_id"] for item in epoch["e2m_source"]["record_content_index"]},
                set(epoch["e2m_source"]["source_record_ids"]),
            )
            self.assertTrue(
                any(
                    item["content_unit_ids"]
                    for item in epoch["e2m_source"]["record_content_index"]
                    if item["claim_record_type"]
                    in {"SOURCE_EVIDENCE", "UNANSWERED", "ANALYSIS_RESULT"}
                )
            )
            ExecutionCoverageEpochStore(root).verify_current(
                task_id=plan.task_id,
                coverage_epoch_id=bundle.coverage_epoch_id,
            )

            _advance_ledger(root)
            ExecutionCoverageEpochStore(root).load(
                task_id=plan.task_id,
                coverage_epoch_id=bundle.coverage_epoch_id,
            )
            with self.assertRaisesRegex(
                ExecutionCoverageEpochStaleError,
                "ClaimLedger snapshot changed",
            ):
                ExecutionCoverageEpochStore(root).verify_current(
                    task_id=plan.task_id,
                    coverage_epoch_id=bundle.coverage_epoch_id,
                )


if __name__ == "__main__":
    unittest.main()
