from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import jsonschema

from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)
from tests.unit.test_delivery_scope_contract import (
    FIXED_NOW,
    _persist_sources_and_plan,
    _proposal,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _store(root: Path) -> DeliveryScopeContractStore:
    return DeliveryScopeContractStore(
        root,
        now=lambda: FIXED_NOW + timedelta(minutes=1),
    )


def _contract_root(
    root: Path,
    task_id: str,
    contract_id: str,
) -> Path:
    return root / task_id / "delivery_scope" / "contracts" / contract_id


def _canonical_bytes(payload: dict[str, object]) -> bytes:
    return (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


class DeliveryScopeContractStoreTests(unittest.TestCase):
    def test_contract_round_trips_with_exact_index_files_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-store")
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )

            stored = _store(root).persist(contract=contract)
            loaded = _store(root).load(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract["delivery_scope_contract_id"],
            )

            self.assertEqual(loaded, stored)
            self.assertEqual(loaded.contract, contract)
            self.assertEqual(
                loaded.contract_artifact,
                loaded.artifact_index["files"][0],
            )
            self.assertEqual(
                loaded.artifact_index_artifact["artifact_type"],
                "research_task_delivery_scope_artifact_index",
            )
            target = _contract_root(
                root,
                plan.task_id,
                contract["delivery_scope_contract_id"],
            )
            self.assertEqual(
                {path.name for path in target.iterdir()},
                {"research_task_delivery_scope_contract.json", "artifact_index.json"},
            )
            self.assertEqual(target.stat().st_mode & 0o777, 0o700)
            self.assertTrue(
                all((path.stat().st_mode & 0o777) == 0o600 for path in target.iterdir())
            )
            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "research_task_delivery_scope_artifact_index.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(
                loaded.artifact_index,
                schema,
                format_checker=jsonschema.FormatChecker(),
            )

            repeated = _store(root).persist(contract=copy.deepcopy(contract))
            self.assertEqual(repeated, stored)

    def test_persist_does_not_change_shared_task_directory_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-shared-mode",
            )
            task_root = root / plan.task_id
            os.chmod(task_root, 0o750)
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )

            _store(root).persist(contract=contract)

            self.assertEqual(task_root.stat().st_mode & 0o777, 0o750)

    def test_contract_index_extra_file_and_symlink_tampering_fail_closed(self) -> None:
        cases = (
            "contract",
            "index",
            "index_time",
            "extra",
            "symlink",
            "hardlink",
            "file_mode",
            "directory_mode",
        )
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                bundle, graph, plan = _persist_sources_and_plan(
                    root,
                    f"scope-store-{case}",
                )
                contract = DeliveryScopeContractCompiler(
                    root,
                    now=lambda: FIXED_NOW,
                ).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=_proposal(graph, plan),
                )
                store = _store(root)
                store.persist(contract=contract)
                target = _contract_root(
                    root,
                    plan.task_id,
                    contract["delivery_scope_contract_id"],
                )
                contract_path = target / "research_task_delivery_scope_contract.json"
                index_path = target / "artifact_index.json"
                if case == "contract":
                    payload = json.loads(contract_path.read_text(encoding="utf-8"))
                    payload["change_reason"] = "A forged reason."
                    contract_path.write_bytes(_canonical_bytes(payload))
                elif case == "index":
                    payload = json.loads(index_path.read_text(encoding="utf-8"))
                    payload["artifact_index_id"] = (
                        "delivery_scope_index_0000000000000000"
                    )
                    index_path.write_bytes(_canonical_bytes(payload))
                elif case == "index_time":
                    payload = json.loads(index_path.read_text(encoding="utf-8"))
                    payload["persisted_at_utc"] = (
                        FIXED_NOW + timedelta(minutes=2)
                    ).isoformat()
                    index_path.write_bytes(_canonical_bytes(payload))
                elif case == "extra":
                    (target / "unindexed.json").write_text("{}\n", encoding="utf-8")
                elif case == "symlink":
                    outside = root / "outside.json"
                    outside.write_bytes(contract_path.read_bytes())
                    contract_path.unlink()
                    os.symlink(outside, contract_path)
                elif case == "hardlink":
                    outside = root / "outside.json"
                    outside.write_bytes(contract_path.read_bytes())
                    contract_path.unlink()
                    os.link(outside, contract_path)
                elif case == "file_mode":
                    os.chmod(contract_path, 0o644)
                else:
                    os.chmod(target, 0o755)

                with self.assertRaises(DeliveryScopeContractStoreError):
                    store.load(
                        task_id=plan.task_id,
                        delivery_scope_contract_id=contract[
                            "delivery_scope_contract_id"
                        ],
                    )

    def test_rehashed_index_cannot_claim_persistence_before_contract_creation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-index-time-order",
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            store = _store(root)
            stored = store.persist(contract=contract)
            index_path = (
                _contract_root(
                    root,
                    plan.task_id,
                    contract["delivery_scope_contract_id"],
                )
                / "artifact_index.json"
            )
            index = json.loads(index_path.read_text(encoding="utf-8"))
            index["persisted_at_utc"] = (
                FIXED_NOW - timedelta(seconds=1)
            ).isoformat()
            identity = {
                key: value
                for key, value in index.items()
                if key != "artifact_index_id"
            }
            index["artifact_index_id"] = (
                "delivery_scope_index_"
                f"{hashlib.sha256(_canonical_bytes(identity)).hexdigest()[:16]}"
            )
            index_path.write_bytes(_canonical_bytes(index))

            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "persistence time precedes",
            ):
                store.load(
                    task_id=stored.task_id,
                    delivery_scope_contract_id=stored.delivery_scope_contract_id,
                )

    def test_decomposition_and_plan_source_tampering_fail_deep_load(self) -> None:
        cases = ("decomposition", "plan", "plan_symlink")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                bundle, graph, plan = _persist_sources_and_plan(
                    root,
                    f"scope-deep-{case}",
                )
                contract = DeliveryScopeContractCompiler(
                    root,
                    now=lambda: FIXED_NOW,
                ).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=_proposal(graph, plan),
                )
                store = _store(root)
                store.persist(contract=contract)
                if case == "decomposition":
                    source_path = (
                        root
                        / plan.task_id
                        / "decomposition"
                        / bundle.decomposition_bundle_id
                        / "research_question_graph.json"
                    )
                else:
                    source_path = (
                        root
                        / plan.task_id
                        / "plans"
                        / plan.plan_id
                        / "research_plan_graph.json"
                    )
                if case == "plan_symlink":
                    outside = root / "outside-plan.json"
                    outside.write_bytes(source_path.read_bytes())
                    source_path.unlink()
                    os.symlink(outside, source_path)
                else:
                    source_path.write_text("{}\n", encoding="utf-8")

                with self.assertRaises(DeliveryScopeContractStoreError):
                    store.load(
                        task_id=plan.task_id,
                        delivery_scope_contract_id=contract[
                            "delivery_scope_contract_id"
                        ],
                    )

    def test_rehashed_contract_cannot_hide_an_unlisted_alternative_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-root-forgery",
            )
            other = replace(plan, plan_id="plan_aaaaaaaaaaaaaaaa")
            ResearchPlanStore(root).persist(other)
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(
                    graph,
                    plan,
                    root_reason="Use the original capability-retrieval result.",
                ),
            )
            forged = copy.deepcopy(contract)
            forged["non_selected_root_plan_ids"] = []
            forged["delivery_scope_contract_id"] = ""
            digest = hashlib.sha256(
                json.dumps(
                    forged,
                    allow_nan=False,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()[:16]
            forged["delivery_scope_contract_id"] = (
                f"delivery_scope_contract_{digest}"
            )

            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "root selection is inconsistent",
            ):
                _store(root).persist(contract=forged)

    def test_later_alternative_root_does_not_invalidate_historical_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-later-root",
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            store = _store(root)
            stored = store.persist(contract=contract)
            ResearchPlanStore(root).persist(
                replace(plan, plan_id="plan_bbbbbbbbbbbbbbbb")
            )

            loaded = store.load(
                task_id=stored.task_id,
                delivery_scope_contract_id=stored.delivery_scope_contract_id,
            )

            self.assertEqual(loaded.contract, contract)

    def test_store_rejects_a_symlinked_task_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-task-symlink",
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            task_root = root / plan.task_id
            moved = root / "moved-task"
            task_root.rename(moved)
            os.symlink(moved, task_root)

            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "must not contain symlinks",
            ):
                _store(root).persist(contract=contract)

    def test_store_rejects_a_symlinked_delivery_scope_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-lock-symlink",
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            delivery_root = root / plan.task_id / "delivery_scope"
            delivery_root.mkdir()
            outside = root / "outside.lock"
            outside.write_bytes(b"")
            os.symlink(outside, delivery_root / ".delivery_scope.lock")

            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "Cannot acquire delivery-scope lock",
            ):
                _store(root).persist(contract=contract)

    def test_retrospective_event_log_prefix_survives_valid_append(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-prefix-append",
            )
            execution = PlanExecutionStore(
                root,
                now=lambda: FIXED_NOW - timedelta(minutes=1),
            )
            started, _ = execution.start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            store = _store(root)
            store.persist(contract=contract)
            prefix_reference = contract["timing_evidence"]["event_log_artifact"]
            execution.record_execution_failed(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
                attempt_id=started.attempt_id,
                error_code="TEST_FAILURE",
                error_message="Expected test failure after contract persistence.",
            )

            loaded = store.load(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract["delivery_scope_contract_id"],
            )
            log_path = root / prefix_reference["relative_path"]
            self.assertGreater(log_path.stat().st_size, prefix_reference["byte_size"])
            self.assertEqual(
                loaded.contract["timing_evidence"]["first_execution_event_id"],
                started.event_id,
            )

    def test_prospective_contract_remains_valid_after_later_execution(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-prospective-later",
            )
            compiled_at = datetime.now(UTC)
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: compiled_at,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )
            store = DeliveryScopeContractStore(
                root,
                now=lambda: datetime.now(UTC) + timedelta(seconds=1),
            )

            stored = store.persist(contract=contract)

            self.assertEqual(stored.contract["contract_timing"], "PROSPECTIVE")

    def test_changed_event_log_prefix_and_invalid_identity_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-prefix-tamper",
            )
            PlanExecutionStore(
                root,
                now=lambda: FIXED_NOW - timedelta(minutes=1),
            ).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            store = _store(root)
            store.persist(contract=contract)
            log_path = (
                root
                / contract["timing_evidence"]["event_log_artifact"][
                    "relative_path"
                ]
            )
            content = log_path.read_bytes()
            log_path.write_bytes(b"X" + content[1:])

            with self.assertRaises(DeliveryScopeContractStoreError):
                store.load(
                    task_id=plan.task_id,
                    delivery_scope_contract_id=contract[
                        "delivery_scope_contract_id"
                    ],
                )
            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "identity is absent",
            ):
                store.persist(contract={})
            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "Invalid task_id",
            ):
                store.load(
                    task_id=123,  # type: ignore[arg-type]
                    delivery_scope_contract_id=contract[
                        "delivery_scope_contract_id"
                    ],
                )
            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "Invalid task_id",
            ):
                store.load(
                    task_id="../escape",
                    delivery_scope_contract_id=contract[
                        "delivery_scope_contract_id"
                    ],
                )

    def test_concurrent_identical_persist_is_idempotent_without_partial_bundle(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-store-concurrent",
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )

            def persist_once() -> str:
                stored = _store(root).persist(contract=copy.deepcopy(contract))
                return stored.delivery_scope_contract_id

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(lambda _: persist_once(), range(2)))

            self.assertEqual(results, [contract["delivery_scope_contract_id"]] * 2)
            target = _contract_root(
                root,
                plan.task_id,
                contract["delivery_scope_contract_id"],
            )
            self.assertEqual(
                {path.name for path in target.iterdir()},
                {"research_task_delivery_scope_contract.json", "artifact_index.json"},
            )
            self.assertFalse(
                list(target.parent.glob(".scope_staging_*")),
            )

    def test_rename_enotempty_race_loads_the_identical_winner(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-store-rename-race",
            )
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: FIXED_NOW,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )
            original_rename = os.rename

            def winner_then_conflict(source: Path, target: Path) -> None:
                original_rename(source, target)
                raise OSError(errno.ENOTEMPTY, "simulated remote winner")

            with patch(
                "pca_research_agent.task_completion.store.os.rename",
                side_effect=winner_then_conflict,
            ):
                stored = _store(root).persist(contract=contract)

            self.assertEqual(stored.contract, contract)


if __name__ == "__main__":
    unittest.main()
