from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator

from pca_research_agent.evidence.method_registry import MethodRegistryError
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageMatrixBundle,
    ExecutionCoverageMatrixStore,
)
from pca_research_agent.task_completion.coverage import ExecutionCoverageEpochBundle
from pca_research_agent.task_completion.current_state import (
    ResearchTaskCompletionStateError,
    ResearchTaskCompletionStateResolver,
)
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflowError,
    ResearchTaskReportWorkflowStore,
)
from pca_research_agent.task_completion.store import DeliveryScopeContractBundle

TASK_ID = "task-current-state"
CONTRACT_ID = "delivery_scope_contract_1111111111111111"
EPOCH_ID = "coverage_epoch_2222222222222222"
SECOND_EPOCH_ID = "coverage_epoch_3333333333333333"
MATRIX_ID = "coverage_matrix_4444444444444444"
WORKFLOW_ID = "research_task_report_workflow_5555555555555555"
RESULT_ID = "research_task_report_result_6666666666666666"
PACKET_ID = "report_writing_packet_7777777777777777"
REPORT_ID = "research_task_report_8888888888888888"


def _artifact(artifact_type: str, name: str) -> dict:
    return {
        "artifact_type": artifact_type,
        "relative_path": f"{TASK_ID}/{name}.json",
        "sha256": "a" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }


def _contract(
    contract_id: str = CONTRACT_ID,
    version: int = 1,
) -> DeliveryScopeContractBundle:
    return DeliveryScopeContractBundle(
        task_id=TASK_ID,
        delivery_scope_contract_id=contract_id,
        contract={"delivery_scope_version": version},
        artifact_index={},
        contract_artifact=_artifact("research_task_delivery_scope_contract", "contract"),
        artifact_index_artifact=_artifact(
            "research_task_delivery_scope_artifact_index",
            "contract-index",
        ),
    )


def _delivery(
    approval_status: str = "APPROVED",
    *,
    contract_id: str = CONTRACT_ID,
    version: int = 1,
) -> dict:
    return {
        "delivery_scope_contract_id": contract_id,
        "delivery_scope_version": version,
        "approval_status": approval_status,
        "approval_workflow_id": "delivery_scope_approval_9999999999999999",
        "approval_id": "delivery_scope_decision_aaaaaaaaaaaaaaaa",
        "contract_artifact": _artifact(
            "research_task_delivery_scope_contract",
            "contract",
        ),
        "approval_manifest_artifact": (
            _artifact(
                "research_task_delivery_scope_approval_manifest",
                "approval",
            )
            if approval_status != "PENDING"
            else None
        ),
    }


def _epoch(epoch_id: str = EPOCH_ID) -> ExecutionCoverageEpochBundle:
    return ExecutionCoverageEpochBundle(
        epoch={
            "coverage_epoch_id": epoch_id,
            "delivery_scope_contract_id": CONTRACT_ID,
        },
        epoch_artifact=_artifact(
            "research_task_execution_coverage_epoch",
            epoch_id,
        ),
        artifact_index={},
        artifact_index_artifact=_artifact(
            "research_task_execution_coverage_epoch_artifact_index",
            f"{epoch_id}-index",
        ),
    )


def _matrix(status: str) -> ExecutionCoverageMatrixBundle:
    return ExecutionCoverageMatrixBundle(
        matrix={
            "coverage_matrix_id": MATRIX_ID,
            "coverage_epoch_id": EPOCH_ID,
            "status": status,
        },
        matrix_artifact=_artifact(
            "research_task_execution_coverage_matrix",
            "matrix",
        ),
        scope_record_links=(),
        scope_record_link_artifacts=(),
        artifact_index={},
        artifact_index_artifact=_artifact(
            "research_task_execution_coverage_matrix_artifact_index",
            "matrix-index",
        ),
    )


def _report(result_id: str = RESULT_ID, status: str = "FULL_RESEARCH_TASK_REPORT_APPROVED") -> dict:
    return {
        "task_id": TASK_ID,
        "workflow_id": WORKFLOW_ID,
        "result_id": result_id,
        "source_report_writing_packet_id": PACKET_ID,
        "status": status,
        "body_status": "COMPLETE_BODY",
        "final_report_id": REPORT_ID if status != "BLOCKED" else None,
    }


def _report_state() -> dict:
    return {
        "workflow_id": WORKFLOW_ID,
        "result_id": RESULT_ID,
        "report_writing_packet_id": PACKET_ID,
        "status": "FULL_RESEARCH_TASK_REPORT_APPROVED",
        "body_status": "COMPLETE_BODY",
        "final_report_id": REPORT_ID,
        "manifest_artifact": _artifact(
            "research_task_report_manifest",
            "report-manifest",
        ),
    }


def _resolver(root: Path) -> ResearchTaskCompletionStateResolver:
    resolver = ResearchTaskCompletionStateResolver(root)
    resolver._contracts = Mock()
    resolver._approvals = Mock()
    resolver._epochs = Mock()
    resolver._matrices = Mock()
    resolver._reports = Mock()
    resolver._terminals = Mock()
    resolver._terminals.validated_terminal_inventory.return_value = (None, {})
    resolver._contracts.lineage.return_value = (_contract(),)
    resolver._delivery_scope_state = Mock(return_value=_delivery())
    resolver._epochs.current_for_contract.return_value = (_epoch(),)
    resolver._matrices.for_epoch.return_value = _matrix("READY_FOR_COMPLETE_REPORT_WRITING")
    resolver._matrices.verify_current.side_effect = lambda **_: (
        resolver._matrices.for_epoch.return_value
    )
    resolver._reports.current_terminals_for_matrix.return_value = ()
    resolver._report_state = Mock(return_value=_report_state())
    return resolver


class ResearchTaskCompletionCurrentStateTests(unittest.TestCase):
    def test_packaged_schema_is_valid(self) -> None:
        schema_path = (
            Path(__file__).resolve().parents[2]
            / "schemas"
            / "research_task_completion_discovery.schema.json"
        )
        Draft202012Validator.check_schema(__import__("json").loads(schema_path.read_text()))

    def test_not_started_is_read_only_and_all_permissions_are_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resolver = _resolver(root)
            resolver._contracts.lineage.return_value = ()

            before = tuple(root.rglob("*"))
            result = resolver.discover(task_id=TASK_ID)
            after = tuple(root.rglob("*"))

        self.assertEqual(result["status"], "NOT_STARTED")
        self.assertEqual(result["next_action"], "PROPOSE_INITIAL_DELIVERY_SCOPE")
        self.assertFalse(any(result["permissions"].values()))
        self.assertEqual(before, after)

    def test_existing_e2n_lineage_takes_precedence_over_upstream_e2c0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._method_materials = Mock()

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "REPORT_REQUIRED")
        self.assertIsNone(result["upstream_frontier"])
        resolver._method_materials.terminal_inventory.assert_not_called()

    def test_multiple_current_e2b_sources_fail_closed_as_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._contracts.lineage.return_value = ()
            resolver._method_materials = Mock()
            resolver._method_material_catalog = Mock(
                catalog_version="1.0.0",
                snapshot_sha256="b" * 64,
            )
            reference = Mock(
                artifact_type="method_material_manifest",
                relative_path=f"{TASK_ID}/manifest.json",
                sha256="c" * 64,
                byte_size=1,
                media_type="application/json",
            )
            base = {
                "catalog_version": "1.0.0",
                "catalog_sha256": "b" * 64,
                "retrieval_date_utc": "2026-08-09",
                "resolved_at_utc": "2026-08-09T00:00:00+00:00",
            }
            resolver._method_materials.terminal_inventory.return_value = (
                (
                    {
                        **base,
                        "source_full_text_workflow_id": "fulltext_1111111111111111",
                        "source_full_text_materialization_id": (
                            "fulltext_result_1111111111111111"
                        ),
                    },
                    reference,
                ),
                (
                    {
                        **base,
                        "source_full_text_workflow_id": "fulltext_2222222222222222",
                        "source_full_text_materialization_id": (
                            "fulltext_result_2222222222222222"
                        ),
                        "catalog_version": "0.9.0",
                        "catalog_sha256": "d" * 64,
                    },
                    reference,
                ),
            )

            with self.assertRaisesRegex(
                ResearchTaskCompletionStateError,
                "more than one E2b source",
            ):
                resolver.discover(task_id=TASK_ID)

    def test_method_registry_failure_is_wrapped_by_current_state_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._contracts.lineage.return_value = ()
            resolver._method_materials = Mock()
            resolver._method_materials.terminal_inventory.return_value = (
                ({"verified_terminal": True}, Mock()),
            )

            with (
                patch(
                    "pca_research_agent.task_completion.current_state."
                    "MethodMaterialCatalog",
                    side_effect=MethodRegistryError("invalid registry /private/path"),
                ),
                self.assertRaisesRegex(
                    ResearchTaskCompletionStateError,
                    "Current Method Registry is invalid",
                ) as raised,
            ):
                resolver.discover(task_id=TASK_ID)

        self.assertNotIn("/private/path", str(raised.exception))

    def test_delivery_scope_head_requires_approval_before_downstream_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._delivery_scope_state.return_value = _delivery("PENDING")

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "DELIVERY_SCOPE_APPROVAL_REQUIRED")
        self.assertEqual(result["next_action"], "COMPLETE_DELIVERY_SCOPE_APPROVAL")
        resolver._epochs.current_for_contract.assert_not_called()

    def test_blocked_delivery_scope_routes_to_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._delivery_scope_state.return_value = _delivery("BLOCKED")

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "DELIVERY_SCOPE_APPROVAL_REQUIRED")
        self.assertEqual(result["next_action"], "RESOLVE_DELIVERY_SCOPE")

    def test_exact_approved_head_without_epoch_opens_only_epoch_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._epochs.current_for_contract.return_value = ()

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "COVERAGE_EPOCH_REQUIRED")
        self.assertTrue(result["permissions"]["can_capture_coverage_epoch"])
        self.assertFalse(result["permissions"]["can_adjudicate_execution_coverage"])

    def test_multiple_current_epochs_fail_closed_without_guessing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._epochs.current_for_contract.return_value = (
                _epoch(SECOND_EPOCH_ID),
                _epoch(),
            )

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "COVERAGE_EPOCH_REVIEW_REQUIRED")
        self.assertEqual(result["candidate_ids"], sorted([EPOCH_ID, SECOND_EPOCH_ID]))
        self.assertFalse(any(result["permissions"].values()))

    def test_current_epoch_without_matrix_opens_only_adjudication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._matrices.for_epoch.return_value = None

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "COVERAGE_ADJUDICATION_REQUIRED")
        self.assertTrue(result["permissions"]["can_adjudicate_execution_coverage"])
        self.assertFalse(result["permissions"]["can_capture_report_writing_inputs"])

    def test_real_matrix_store_returns_none_before_first_adjudication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            before = tuple(root.rglob("*"))

            matrix = ExecutionCoverageMatrixStore(root).for_epoch(
                task_id=TASK_ID,
                coverage_epoch_id=EPOCH_ID,
            )

            after = tuple(root.rglob("*"))

        self.assertIsNone(matrix)
        self.assertEqual(before, after)

    def test_resolver_reaches_adjudication_with_real_empty_matrix_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            resolver = _resolver(root)
            resolver._matrices = ExecutionCoverageMatrixStore(root)

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "COVERAGE_ADJUDICATION_REQUIRED")
        self.assertEqual(result["coverage_epoch"]["coverage_epoch_id"], EPOCH_ID)
        self.assertTrue(result["permissions"]["can_adjudicate_execution_coverage"])

    def test_shared_lineage_reader_never_creates_a_missing_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            before = tuple(root.rglob("*"))

            with (
                self.assertRaisesRegex(
                    ResearchPlanStoreError,
                    "lineage lock is absent or unsafe",
                ),
                ResearchPlanStore(root).lineage_read_lock(task_id=TASK_ID),
            ):
                self.fail("A missing shared lock must fail before entering")

            after = tuple(root.rglob("*"))

        self.assertEqual(before, after)

    def test_shared_lineage_reader_rejects_nested_exclusive_upgrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ResearchPlanStore(Path(tmp).resolve())
            with store.lineage_lock(task_id=TASK_ID):
                pass

            with (
                store.lineage_read_lock(task_id=TASK_ID),
                self.assertRaisesRegex(
                    ResearchPlanStoreError,
                    "Cannot acquire an exclusive lineage lock",
                ),
                store.lineage_lock(task_id=TASK_ID),
            ):
                self.fail("A shared lineage hold must not silently become exclusive")

    def test_replan_matrix_never_opens_report_or_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._matrices.for_epoch.return_value = _matrix("REPLAN_REQUIRED")

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "REPLAN_REQUIRED")
        self.assertEqual(result["next_action"], "REPLAN_OR_RESOLVE_EXECUTION")
        self.assertFalse(any(result["permissions"].values()))

    def test_blocked_matrix_opens_only_explicit_terminal_preparation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._matrices.for_epoch.return_value = _matrix("BLOCKED")

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "TERMINAL_DECISION_REQUIRED")
        self.assertTrue(result["permissions"]["can_prepare_terminal_decision"])
        resolver._reports.current_terminals_for_matrix.assert_not_called()

    def test_ready_matrix_without_approved_report_opens_report_capture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._reports.current_terminals_for_matrix.return_value = (
                _report(status="BLOCKED"),
            )

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "REPORT_REQUIRED")
        self.assertEqual(result["candidate_ids"], [])
        self.assertTrue(result["permissions"]["can_capture_report_writing_inputs"])

    def test_multiple_approved_reports_require_explicit_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            second_result = "research_task_report_result_bbbbbbbbbbbbbbbb"
            resolver._reports.current_terminals_for_matrix.return_value = (
                _report(second_result),
                _report(),
            )

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "REPORT_REVIEW_REQUIRED")
        self.assertEqual(result["candidate_ids"], sorted([RESULT_ID, second_result]))
        self.assertFalse(any(result["permissions"].values()))

    def test_unique_approved_report_opens_exact_terminal_preparation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._reports.current_terminals_for_matrix.return_value = (_report(),)

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "TERMINAL_DECISION_REQUIRED")
        self.assertEqual(result["report"]["workflow_id"], WORKFLOW_ID)
        self.assertEqual(result["report"]["result_id"], RESULT_ID)
        self.assertTrue(result["permissions"]["can_prepare_terminal_decision"])

    def test_terminal_pointer_is_authoritative_when_contract_head_is_unchanged(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            terminal_id = "research_task_terminal_cccccccccccccccc"
            pointer = {
                "current_terminal_decision_id": ("research_task_terminal_cccccccccccccccc"),
                "delivery_scope_contract_id": CONTRACT_ID,
                "delivery_scope_version": 1,
            }
            terminal_manifest = {"terminal_decision_id": terminal_id}
            resolver._terminals.validated_terminal_inventory.return_value = (
                pointer,
                {terminal_id: terminal_manifest},
            )
            expected = {"status": "TERMINAL"}
            resolver._terminal_state = Mock(return_value=expected)

            result = resolver.discover(task_id=TASK_ID)

        self.assertIs(result, expected)
        resolver._contracts.lineage.assert_called_once_with(task_id=TASK_ID)
        resolver._terminal_state.assert_called_once_with(
            TASK_ID,
            pointer,
            terminal_manifest=terminal_manifest,
        )

    def test_terminal_state_consumes_verified_manifest_without_reloading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            terminal_id = "research_task_terminal_cccccccccccccccc"
            terminal_manifest = {
                "terminal_decision_id": terminal_id,
                "workflow_id": "research_task_completion_workflow_aaaaaaaaaaaaaaaa",
                "completion_packet_id": (
                    "research_task_completion_packet_bbbbbbbbbbbbbbbb"
                ),
                "task_status": "COMPLETED",
                "delivery_scope_contract_id": CONTRACT_ID,
            }
            resolver._terminals.load_stage.return_value = {
                "coverage_epoch_id": EPOCH_ID,
                "coverage_matrix_id": MATRIX_ID,
                "report_source": {
                    "workflow_id": WORKFLOW_ID,
                    "result_id": RESULT_ID,
                },
            }
            resolver._contracts.load.return_value = _contract()
            resolver._epochs.load.return_value = _epoch()
            resolver._matrices.load.return_value = _matrix(
                "READY_FOR_COMPLETE_REPORT_WRITING"
            )
            resolver._reports.load_manifest.return_value = _report()
            pointer = {
                "terminal_manifest_artifact": _artifact(
                    "research_task_terminal_manifest",
                    "terminal-manifest",
                )
            }

            result = resolver._terminal_state(
                TASK_ID,
                pointer,
                terminal_manifest=terminal_manifest,
            )

        self.assertEqual(result["status"], "TERMINAL")
        self.assertEqual(result["terminal"]["terminal_decision_id"], terminal_id)
        resolver._terminals.load_manifest.assert_not_called()

    def test_new_contract_after_terminal_resumes_from_new_head(self) -> None:
        successor_id = "delivery_scope_contract_dddddddddddddddd"
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            terminal_id = "research_task_terminal_cccccccccccccccc"
            resolver._terminals.validated_terminal_inventory.return_value = ({
                "current_terminal_decision_id": ("research_task_terminal_cccccccccccccccc"),
                "delivery_scope_contract_id": CONTRACT_ID,
                "delivery_scope_version": 1,
            }, {terminal_id: {"terminal_decision_id": terminal_id}})
            resolver._contracts.lineage.return_value = (
                _contract(),
                _contract(successor_id, 2),
            )
            resolver._delivery_scope_state.return_value = _delivery(
                contract_id=successor_id,
                version=2,
            )
            resolver._epochs.current_for_contract.return_value = ()
            resolver._terminal_state = Mock()

            result = resolver.discover(task_id=TASK_ID)

        self.assertEqual(result["status"], "COVERAGE_EPOCH_REQUIRED")
        self.assertEqual(
            result["delivery_scope"]["delivery_scope_contract_id"],
            successor_id,
        )
        resolver._terminal_state.assert_not_called()
        resolver._epochs.current_for_contract.assert_called_once_with(
            task_id=TASK_ID,
            delivery_scope_contract_id=successor_id,
        )

    def test_terminal_pointer_missing_from_verified_inventory_fails_typed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            resolver._terminals.validated_terminal_inventory.return_value = (
                {
                    "current_terminal_decision_id": (
                        "research_task_terminal_cccccccccccccccc"
                    ),
                    "delivery_scope_contract_id": CONTRACT_ID,
                    "delivery_scope_version": 1,
                },
                {},
            )

            with self.assertRaisesRegex(
                ResearchTaskCompletionStateError,
                "omitted its current terminal",
            ):
                resolver.discover(task_id=TASK_ID)

    def test_invalid_task_identity_fails_before_store_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            resolver = _resolver(Path(tmp))
            with self.assertRaisesRegex(
                ResearchTaskCompletionStateError,
                "Invalid ResearchTask identity",
            ):
                resolver.discover(task_id="../escape")

        resolver._terminals.validated_terminal_inventory.assert_not_called()

    def test_shared_workflow_inventory_is_read_only_but_need_not_be_private(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            workflows = root / TASK_ID / "workflows"
            workflows.mkdir(parents=True)
            os.chmod(workflows, 0o755)
            store = ResearchTaskReportWorkflowStore(root)

            self.assertEqual(
                store.current_terminals_for_matrix(
                    task_id=TASK_ID,
                    coverage_matrix_id=MATRIX_ID,
                ),
                (),
            )

            os.chmod(workflows, 0o775)
            with self.assertRaisesRegex(
                ResearchTaskReportWorkflowError,
                "Cannot enumerate E2p-b2 workflow inventory",
            ):
                store.current_terminals_for_matrix(
                    task_id=TASK_ID,
                    coverage_matrix_id=MATRIX_ID,
                )


if __name__ == "__main__":
    unittest.main()
