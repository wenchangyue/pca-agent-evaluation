from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from pca_research_agent.runtime.events import RunStage
from pca_research_agent.task_completion.adjudication import ExecutionCoverageMatrixBundle
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochBundle,
    _canonical_json_bytes,
)
from pca_research_agent.task_completion.report_validation import research_task_report_id
from pca_research_agent.task_completion.report_workflow import ResearchTaskReportWorkflow
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputCapture,
)
from pca_research_agent.task_completion.store import DeliveryScopeContractStore
from pca_research_agent.task_completion.terminal import (
    ResearchTaskTerminalDecisionError,
    ResearchTaskTerminalDecisionWorkflow,
    _contract_descends_from,
    _reference_existing,
    _validate_terminal_predecessor,
    _VerifiedSources,
)
from pca_research_agent.task_completion.versioning import (
    DeliveryScopeContractVersionCompiler,
)
from tests.unit.test_delivery_scope_versioning import _approved_parent, _reduction
from tests.unit.test_execution_coverage_adjudication import FIXED_NOW
from tests.unit.test_research_task_report_workflow import (
    _decision as _e2p_decision,
)
from tests.unit.test_research_task_report_workflow import _review as _e2p_review
from tests.unit.test_research_task_report_writing_inputs import _complete_ready_matrix

TASK_ID = "task-e2q-fixture"
CONTRACT_ID = "delivery_scope_contract_1111111111111111"
EPOCH_ID = "coverage_epoch_2222222222222222"
MATRIX_ID = "coverage_matrix_3333333333333333"
PLAN_ID = "plan_4444444444444444"
REPORT_WORKFLOW_ID = "research_task_report_workflow_5555555555555555"
REPORT_RESULT_ID = "research_task_report_result_6666666666666666"
REPORT_ID = "research_task_report_7777777777777777"
NOW = datetime(2030, 1, 2, 0, 10, tzinfo=UTC)


def _write_source(
    root: Path,
    name: str,
    *,
    artifact_type: str,
    payload: dict | None = None,
    content: bytes | None = None,
    media_type: str = "application/json",
) -> dict:
    directory = root / TASK_ID / "e2q_source_fixture"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(root / TASK_ID, 0o700)
    os.chmod(directory, 0o700)
    path = directory / name
    path.write_bytes(content if content is not None else _canonical_json_bytes(payload or {}))
    os.chmod(path, 0o600)
    return _reference_existing(
        root,
        path,
        artifact_type=artifact_type,
        media_type=media_type,
    )


def _sources(
    root: Path,
    *,
    coverage_status: str,
    body_status: str | None,
    gaps: list[str] | None = None,
    matrix_suffix: str = "a",
) -> _VerifiedSources:
    matrix_artifact = _write_source(
        root,
        f"matrix-{matrix_suffix}.json",
        artifact_type="research_task_execution_coverage_matrix",
        payload={"fixture": f"matrix-{matrix_suffix}"},
    )
    matrix_index = _write_source(
        root,
        f"matrix-index-{matrix_suffix}.json",
        artifact_type="research_task_execution_coverage_matrix_artifact_index",
        payload={"fixture": f"matrix-index-{matrix_suffix}"},
    )
    epoch_artifact = _write_source(
        root,
        f"epoch-{matrix_suffix}.json",
        artifact_type="research_task_execution_coverage_epoch",
        payload={"fixture": f"epoch-{matrix_suffix}"},
    )
    epoch_index = _write_source(
        root,
        f"epoch-index-{matrix_suffix}.json",
        artifact_type="research_task_execution_coverage_epoch_artifact_index",
        payload={"fixture": f"epoch-index-{matrix_suffix}"},
    )
    contract_artifact = _write_source(
        root,
        f"contract-{matrix_suffix}.json",
        artifact_type="research_task_delivery_scope_contract",
        payload={"fixture": f"contract-{matrix_suffix}"},
    )
    contract_index = _write_source(
        root,
        f"contract-index-{matrix_suffix}.json",
        artifact_type="research_task_delivery_scope_artifact_index",
        payload={"fixture": f"contract-index-{matrix_suffix}"},
    )
    approval_artifact = _write_source(
        root,
        f"approval-{matrix_suffix}.json",
        artifact_type="research_task_delivery_scope_approval_manifest",
        payload={"fixture": f"approval-{matrix_suffix}"},
    )
    approval_index = _write_source(
        root,
        f"approval-index-{matrix_suffix}.json",
        artifact_type="research_task_delivery_scope_approval_artifact_index",
        payload={"fixture": f"approval-index-{matrix_suffix}"},
    )
    event_snapshot = _write_source(
        root,
        f"plan-events-{matrix_suffix}.jsonl",
        artifact_type="plan_event_log_snapshot",
        content=b'{"fixture":"event"}\n',
        media_type="application/x-ndjson",
    )
    source_artifacts = [
        matrix_artifact,
        matrix_index,
        epoch_artifact,
        epoch_index,
        contract_artifact,
        contract_index,
        approval_artifact,
        approval_index,
    ]
    report_manifest = None
    report_manifest_artifact = None
    report_index_artifact = None
    report_json_artifact = None
    if body_status is not None:
        report_manifest_artifact = _write_source(
            root,
            f"report-manifest-{matrix_suffix}.json",
            artifact_type="research_task_report_manifest",
            payload={"fixture": f"report-manifest-{matrix_suffix}"},
        )
        report_index_artifact = _write_source(
            root,
            f"report-index-{matrix_suffix}.json",
            artifact_type="research_task_report_artifact_index",
            payload={"fixture": f"report-index-{matrix_suffix}"},
        )
        report_json_artifact = _write_source(
            root,
            f"report-{matrix_suffix}.json",
            artifact_type="research_task_report",
            payload={"fixture": f"report-{matrix_suffix}"},
        )
        source_artifacts.extend(
            [report_manifest_artifact, report_index_artifact, report_json_artifact]
        )
        report_manifest = {
            "workflow_id": REPORT_WORKFLOW_ID,
            "result_id": REPORT_RESULT_ID,
            "status": "FULL_RESEARCH_TASK_REPORT_APPROVED",
            "body_status": body_status,
            "final_report_id": REPORT_ID,
            "researcher_decided_at_utc": (NOW - timedelta(minutes=2)).isoformat(),
            "permissions": {"can_enter_e2q": True},
        }
    matrix = {
        "task_id": TASK_ID,
        "coverage_matrix_id": MATRIX_ID[:-1] + matrix_suffix,
        "coverage_epoch_id": EPOCH_ID,
        "delivery_scope_contract_id": CONTRACT_ID,
        "delivery_scope_version": 1,
        "head_plan_id": PLAN_ID,
        "head_plan_version": 1,
        "status": coverage_status,
        "summary": {
            "required_scope_count": 1,
            "satisfied_required_scope_count": (
                1 if coverage_status == "READY_FOR_COMPLETE_REPORT_WRITING" else 0
            ),
            "required_delivery_count": 1,
            "satisfied_required_delivery_count": (
                1 if coverage_status == "READY_FOR_COMPLETE_REPORT_WRITING" else 0
            ),
        },
        "gaps": gaps or [],
        "evaluated_at_utc": (NOW - timedelta(minutes=3)).isoformat(),
    }
    epoch = {
        "task_id": TASK_ID,
        "coverage_epoch_id": EPOCH_ID,
        "delivery_scope_contract_id": CONTRACT_ID,
        "delivery_scope_version": 1,
        "head_plan_id": PLAN_ID,
        "head_plan_version": 1,
        "plan_lineage": [
            {
                "lineage_position": 1,
                "plan_id": PLAN_ID,
                "plan_version": 1,
                "event_count": 1,
                "last_event_id": "plan_event_8888888888888888",
                "event_log_snapshot_artifact": event_snapshot,
            }
        ],
        "claim_ledger_artifact": None,
        "claim_ledger_snapshot_id": None,
        "claim_ledger_version": None,
        "e2m_source": None,
        "delivery_scope": {
            "contract_artifact": contract_artifact,
            "contract_artifact_index": contract_index,
            "approval_artifact": approval_artifact,
        },
        "captured_at_utc": (NOW - timedelta(minutes=4)).isoformat(),
    }
    return _VerifiedSources(
        matrix=ExecutionCoverageMatrixBundle(
            matrix=matrix,
            matrix_artifact=matrix_artifact,
            scope_record_links=(),
            scope_record_link_artifacts=(),
            artifact_index={},
            artifact_index_artifact=matrix_index,
        ),
        epoch=ExecutionCoverageEpochBundle(
            epoch=epoch,
            epoch_artifact=epoch_artifact,
            artifact_index={},
            artifact_index_artifact=epoch_index,
        ),
        report_manifest=report_manifest,
        report_manifest_artifact=report_manifest_artifact,
        report_index_artifact=report_index_artifact,
        report_json_artifact=report_json_artifact,
        source_artifacts=tuple(source_artifacts),
    )


def _decision(action: str, *, researcher_id: str = "researcher-e2q") -> dict:
    report = action in {"APPROVE_COMPLETE", "ACCEPT_PARTIAL_AND_CLOSE"}
    failed = action == "CONFIRM_FAILED"
    return {
        "researcher_id": researcher_id,
        "action": action,
        "confirmed_exact_sources_and_contract": True,
        "confirmed_effect_for_this_contract_version": True,
        "confirmed_report_status_gaps_and_limits": report,
        "confirmed_retry_exhausted": failed,
        "confirmed_no_viable_alternative": failed,
        "confirmed_no_acceptable_partial_deliverable": failed,
        "decision_reason": f"Researcher selected {action}.",
    }


def _real_report(packet: dict) -> dict:
    scope = next(
        row
        for row in packet["scope_source_catalog"]
        if row["allowed_claim_record_ids"] and row["allowed_content_unit_ids"]
    )
    claim = next(
        row
        for row in packet["claim_record_catalog"]
        if row["claim_record_id"] in scope["allowed_claim_record_ids"]
    )
    claim_id = str(claim["claim_record_id"])
    content = next(
        row
        for row in packet["content_unit_catalog"]
        if row["claim_record_id"] == claim_id
        and row["content_unit_id"] in scope["allowed_content_unit_ids"]
    )
    artifact = next(
        row
        for row in packet["source_artifact_catalog"]
        if row["source_artifact_id"] in scope["allowed_source_artifact_ids"]
        and set(row["source_claim_record_ids"]).issubset({claim_id})
        and row["artifact_role"] == "SCOPE_EVIDENCE"
    )
    link_id = next(
        link_id
        for link_id in claim["scope_record_link_ids"]
        if link_id in scope["scope_record_link_ids"]
    )
    sections = list(packet["writing_policy"]["required_body_sections"])
    units = [
        {
            "narrative_unit_id": f"narrative_unit_{position:016x}",
            "section": section,
            "position": 1,
            "text": "The admitted source supports this scoped statement.",
            "unit_role": "PARAPHRASE",
            "source_scope_item_ids": [scope["scope_item_id"]],
            "source_scope_record_link_ids": [link_id],
            "source_claim_record_ids": [claim_id],
            "source_content_unit_ids": [content["content_unit_id"]],
            "source_artifact_ids": [artifact["source_artifact_id"]],
            "allowed_claim_strength": claim["allowed_claim_strength"],
            "scope": {
                "scope_item_ids": [scope["scope_item_id"]],
                "claim_record_scopes": [
                    {
                        "claim_record_id": claim_id,
                        "scope": claim["record"]["scope"],
                    }
                ],
            },
            "numeric_token_trace": [],
            "citation_trace": [],
            "review_status": "PENDING_INDEPENDENT_REVIEW",
        }
        for position, section in enumerate(sections, start=1)
    ]
    report = {
        "schema_version": "1.0.0",
        "report_id": "research_task_report_0000000000000000",
        "report_version": 1,
        "task_id": packet["task_id"],
        "report_kind": "SOURCE_BOUND_FULL_RESEARCH_TASK_REPORT",
        "body_status": packet["writing_mode"],
        "title": "Source-bound ResearchTask report",
        "generated_at_utc": (FIXED_NOW + timedelta(minutes=3)).isoformat(),
        "generated_by": "CONTROLLED_E2P_RESEARCH_TASK_REPORT_WRITER_V0.1",
        "source_report_writing_packet_id": packet["report_writing_packet_id"],
        "source_coverage_matrix_id": packet["coverage_matrix_id"],
        "source_coverage_epoch_id": packet["coverage_epoch_id"],
        "source_delivery_scope_contract_id": packet[
            "delivery_scope_contract_id"
        ],
        "section_order": sections,
        "sections": [
            {
                "section_id": section,
                "position": position,
                "heading": section.replace("_", " ").title(),
                "narrative_unit_ids": [units[position - 1]["narrative_unit_id"]],
            }
            for position, section in enumerate(sections, start=1)
        ],
        "narrative_units": units,
        "abstract": None,
        "discussion": None,
        "conclusion": None,
        "coverage_gaps": packet["coverage_gaps"],
        "required_coverage_gaps": packet["required_coverage_gaps"],
        "writing_mode_reason_codes": packet["writing_mode_reason_codes"],
        "e2m_source_status": packet["e2m_source_status"],
        "permissions": {
            "complete_body_generated": packet["writing_mode"] == "COMPLETE_BODY",
            "can_proceed_to_task_completion_decision": False,
            "can_mark_research_task_complete": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    report["report_id"] = research_task_report_id(report)
    return report


class ResearchTaskTerminalDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name).resolve()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _workflow(self) -> ResearchTaskTerminalDecisionWorkflow:
        return ResearchTaskTerminalDecisionWorkflow(self.root, now=lambda: NOW)

    def _run(self, sources: _VerifiedSources, action: str) -> dict:
        workflow = self._workflow()
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=sources,
        ):
            prepared = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(sources.matrix.matrix["coverage_matrix_id"]),
                report_workflow_id=(
                    REPORT_WORKFLOW_ID if sources.report_manifest is not None else None
                ),
                report_result_id=(
                    REPORT_RESULT_ID if sources.report_manifest is not None else None
                ),
            )
            return workflow.decide(
                task_id=TASK_ID,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(action),
            )

    def test_complete_is_source_bound_immutable_and_does_not_upgrade_science(self) -> None:
        sources = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
        )
        result = self._run(sources, "APPROVE_COMPLETE")
        manifest = result["research_task_terminal_manifest"]
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(
            result["decision_workflow_state"]["status"], "COMPLETED"
        )
        self.assertTrue(manifest["permissions"]["research_task_completed"])
        self.assertFalse(manifest["permissions"]["hypothesis_validated"])
        self.assertFalse(manifest["permissions"]["causal_conclusion_authorized"])
        self.assertEqual(
            result["current_research_task_terminal_pointer"]["task_status"],
            "COMPLETED",
        )
        events = self._workflow()._events.events(
            task_id=TASK_ID, workflow_id=str(manifest["workflow_id"])
        )
        self.assertEqual(
            [event.stage for event in events],
            [
                RunStage.RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED,
                RunStage.RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED,
                RunStage.RESEARCH_TASK_COMPLETED,
            ],
        )

    def test_partial_failed_and_cancelled_are_distinct_terminals(self) -> None:
        cases = (
            (
                "READY_FOR_PARTIAL_REPORT_WRITING",
                "PARTIAL",
                ["scope:missing"],
                "ACCEPT_PARTIAL_AND_CLOSE",
                "PARTIAL",
            ),
            (
                "READY_FOR_PARTIAL_REPORT_WRITING",
                "PARTIAL",
                [],
                "ACCEPT_PARTIAL_AND_CLOSE",
                "PARTIAL",
            ),
            ("BLOCKED", None, ["scope:blocked"], "CONFIRM_FAILED", "FAILED"),
            ("REPLAN_REQUIRED", None, ["scope:unstarted"], "CANCEL_TASK", "CANCELLED"),
        )
        for index, (coverage, body, gaps, action, expected) in enumerate(cases):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory).resolve()
                sources = _sources(
                    self.root,
                    coverage_status=coverage,
                    body_status=body,
                    gaps=gaps,
                    matrix_suffix=hex(index + 10)[2:],
                )
                result = self._run(sources, action)
                self.assertEqual(result["status"], expected)
                self.assertFalse(
                    result["research_task_terminal_manifest"]["permissions"][
                        "research_task_completed"
                    ]
                )

    def test_continue_or_replan_records_action_but_creates_no_terminal(self) -> None:
        sources = _sources(
            self.root,
            coverage_status="REPLAN_REQUIRED",
            body_status=None,
            gaps=["scope:not-started"],
        )
        workflow = self._workflow()
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=sources,
        ):
            prepared = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(sources.matrix.matrix["coverage_matrix_id"]),
            )
            result = workflow.decide(
                task_id=TASK_ID,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision("CONTINUE_OR_REPLAN"),
            )
        self.assertEqual(result["status"], "ACTIVE")
        self.assertFalse(result["terminal_created"])
        self.assertTrue(result["workflow_closed_for_this_source_snapshot"])
        self.assertEqual(
            result["decision_workflow_state"]["status"], "ACTIVE"
        )
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=sources,
        ), self.assertRaisesRegex(
            ResearchTaskTerminalDecisionError, "already differs|already has another|differs"
        ):
            workflow.decide(
                task_id=TASK_ID,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision("CANCEL_TASK"),
            )
        self.assertIsNone(workflow.store.load_current(task_id=TASK_ID))
        terminal_root = self.root / TASK_ID / "task_completion" / "terminals"
        self.assertFalse(terminal_root.exists())

    def test_ineligible_complete_and_incomplete_failure_attestation_are_rejected(self) -> None:
        sources = _sources(
            self.root,
            coverage_status="READY_FOR_PARTIAL_REPORT_WRITING",
            body_status="PARTIAL",
            gaps=["scope:missing"],
        )
        workflow = self._workflow()
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=sources,
        ):
            prepared = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(sources.matrix.matrix["coverage_matrix_id"]),
                report_workflow_id=REPORT_WORKFLOW_ID,
                report_result_id=REPORT_RESULT_ID,
            )
            with self.assertRaisesRegex(
                ResearchTaskTerminalDecisionError, "not eligible"
            ):
                workflow.decide(
                    task_id=TASK_ID,
                    workflow_id=str(prepared["workflow_id"]),
                    researcher_decision=_decision("APPROVE_COMPLETE"),
                )

        with tempfile.TemporaryDirectory() as directory:
            self.root = Path(directory).resolve()
            blocked = _sources(
                self.root,
                coverage_status="BLOCKED",
                body_status=None,
                gaps=["scope:blocked"],
            )
            workflow = self._workflow()
            with patch(
                "pca_research_agent.task_completion.terminal._load_sources",
                return_value=blocked,
            ):
                prepared = workflow.prepare(
                    task_id=TASK_ID,
                    coverage_matrix_id=str(blocked.matrix.matrix["coverage_matrix_id"]),
                )
                decision = _decision("CONFIRM_FAILED")
                decision["confirmed_no_viable_alternative"] = False
                with self.assertRaisesRegex(
                    ResearchTaskTerminalDecisionError, "failure attestations"
                ):
                    workflow.decide(
                        task_id=TASK_ID,
                        workflow_id=str(prepared["workflow_id"]),
                        researcher_decision=decision,
                    )

    def test_source_drift_after_prepare_fails_closed(self) -> None:
        sources = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
        )
        workflow = self._workflow()
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=sources,
        ):
            prepared = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(sources.matrix.matrix["coverage_matrix_id"]),
                report_workflow_id=REPORT_WORKFLOW_ID,
                report_result_id=REPORT_RESULT_ID,
            )
        drifted = copy.deepcopy(sources)
        drifted.matrix.matrix["gaps"] = ["scope:drifted"]
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=drifted,
        ), self.assertRaisesRegex(
            ResearchTaskTerminalDecisionError,
            "inventory differs|packet changed|no longer reproduce",
        ):
            workflow.decide(
                task_id=TASK_ID,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision("APPROVE_COMPLETE"),
            )

    def test_retry_recovers_manifest_before_terminal_event(self) -> None:
        sources = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
        )
        workflow = self._workflow()
        original_append = workflow._events.append
        failed_once = False

        def fail_terminal_once(**kwargs):
            nonlocal failed_once
            if kwargs["stage"] is RunStage.RESEARCH_TASK_COMPLETED and not failed_once:
                failed_once = True
                raise RuntimeError("simulated E2q terminal-event failure")
            return original_append(**kwargs)

        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=sources,
        ):
            prepared = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(sources.matrix.matrix["coverage_matrix_id"]),
                report_workflow_id=REPORT_WORKFLOW_ID,
                report_result_id=REPORT_RESULT_ID,
            )
            with patch.object(
                workflow._events, "append", side_effect=fail_terminal_once
            ), self.assertRaisesRegex(RuntimeError, "terminal-event failure"):
                workflow.decide(
                    task_id=TASK_ID,
                    workflow_id=str(prepared["workflow_id"]),
                    researcher_decision=_decision("APPROVE_COMPLETE"),
                )
            self.assertIsNone(workflow.store.load_current(task_id=TASK_ID))
            newer_sources = _sources(
                self.root,
                coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
                body_status="COMPLETE_BODY",
                matrix_suffix="b",
            )

            def load_by_matrix(*_args, **kwargs):
                if kwargs["coverage_matrix_id"] == sources.matrix.coverage_matrix_id:
                    return sources
                return newer_sources

            with patch(
                "pca_research_agent.task_completion.terminal._load_sources",
                side_effect=load_by_matrix,
            ), self.assertRaisesRegex(
                ResearchTaskTerminalDecisionError,
                "exists without a current pointer",
            ):
                workflow.prepare(
                    task_id=TASK_ID,
                    coverage_matrix_id=str(
                        newer_sources.matrix.matrix["coverage_matrix_id"]
                    ),
                    report_workflow_id=REPORT_WORKFLOW_ID,
                    report_result_id=REPORT_RESULT_ID,
                )
            recovered = workflow.decide(
                task_id=TASK_ID,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision("APPROVE_COMPLETE"),
            )
        self.assertEqual(recovered["status"], "COMPLETED")
        self.assertTrue(recovered["terminal_created"])

    def test_current_pointer_tampering_and_terminal_orphan_staging_fail_closed(self) -> None:
        sources = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
        )
        result = self._run(sources, "APPROVE_COMPLETE")
        current_path = self.root / TASK_ID / "task_completion" / "state" / "current.json"
        current = copy.deepcopy(result["current_research_task_terminal_pointer"])
        current["task_status"] = "FAILED"
        current_path.write_bytes(_canonical_json_bytes(current))
        os.chmod(current_path, 0o600)
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            return_value=sources,
        ), self.assertRaisesRegex(
            ResearchTaskTerminalDecisionError, "differs from its terminal"
        ):
            self._workflow().store.load_current(task_id=TASK_ID)

        with tempfile.TemporaryDirectory() as directory:
            self.root = Path(directory).resolve()
            sources = _sources(
                self.root,
                coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
                body_status="COMPLETE_BODY",
            )
            workflow = self._workflow()
            with patch(
                "pca_research_agent.task_completion.terminal._load_sources",
                return_value=sources,
            ):
                prepared = workflow.prepare(
                    task_id=TASK_ID,
                    coverage_matrix_id=str(sources.matrix.matrix["coverage_matrix_id"]),
                    report_workflow_id=REPORT_WORKFLOW_ID,
                    report_result_id=REPORT_RESULT_ID,
                )
                terminal_id = "research_task_terminal_" + hashlib.sha256(
                    str(prepared["workflow_id"]).encode()
                ).hexdigest()[:16]
                terminal_root = (
                    self.root / TASK_ID / "task_completion" / "terminals"
                )
                terminal_root.mkdir(parents=True, mode=0o700)
                os.chmod(terminal_root, 0o700)
                orphan = terminal_root / f".{terminal_id}.orphan"
                orphan.mkdir(mode=0o700)
                with self.assertRaisesRegex(
                    ResearchTaskTerminalDecisionError,
                    "orphaned terminal staging|inventory contains an unexpected",
                ):
                    workflow.decide(
                        task_id=TASK_ID,
                        workflow_id=str(prepared["workflow_id"]),
                        researcher_decision=_decision("APPROVE_COMPLETE"),
                    )

    def test_new_contract_terminal_advances_pointer_and_preserves_old_terminal(self) -> None:
        first = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
            matrix_suffix="a",
        )
        second = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
            matrix_suffix="b",
        )
        second_contract_id = "delivery_scope_contract_9999999999999999"
        second_epoch_id = "coverage_epoch_aaaaaaaaaaaaaaaa"
        second.matrix.matrix["delivery_scope_contract_id"] = second_contract_id
        second.matrix.matrix["delivery_scope_version"] = 2
        second.matrix.matrix["coverage_epoch_id"] = second_epoch_id
        second.epoch.epoch["delivery_scope_contract_id"] = second_contract_id
        second.epoch.epoch["delivery_scope_version"] = 2
        second.epoch.epoch["coverage_epoch_id"] = second_epoch_id

        by_matrix = {
            str(first.matrix.matrix["coverage_matrix_id"]): first,
            str(second.matrix.matrix["coverage_matrix_id"]): second,
        }

        def load_sources(*_args, **kwargs):
            return by_matrix[str(kwargs["coverage_matrix_id"])]

        workflow = self._workflow()
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            side_effect=load_sources,
        ), patch(
            "pca_research_agent.task_completion.terminal._contract_descends_from",
            return_value=True,
        ):
            prepared_first = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(first.matrix.matrix["coverage_matrix_id"]),
                report_workflow_id=REPORT_WORKFLOW_ID,
                report_result_id=REPORT_RESULT_ID,
            )
            result_first = workflow.decide(
                task_id=TASK_ID,
                workflow_id=str(prepared_first["workflow_id"]),
                researcher_decision=_decision("APPROVE_COMPLETE"),
            )
            prepared_second = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(second.matrix.matrix["coverage_matrix_id"]),
                report_workflow_id=REPORT_WORKFLOW_ID,
                report_result_id=REPORT_RESULT_ID,
            )
            result_second = workflow.decide(
                task_id=TASK_ID,
                workflow_id=str(prepared_second["workflow_id"]),
                researcher_decision=_decision("APPROVE_COMPLETE"),
            )
            old_manifest = workflow.store.load_manifest(
                task_id=TASK_ID,
                terminal_decision_id=str(result_first["terminal_decision_id"]),
            )

        self.assertEqual(old_manifest["delivery_scope_version"], 1)
        self.assertEqual(
            result_second["current_research_task_terminal_pointer"][
                "delivery_scope_version"
            ],
            2,
        )
        self.assertEqual(
            result_second["research_task_terminal_manifest"]["previous_terminal"][
                "terminal_decision_id"
            ],
            result_first["terminal_decision_id"],
        )

    def test_historical_terminal_manifest_index_and_source_tampering_fail_closed(
        self,
    ) -> None:
        for target in ("manifest", "index", "source"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory).resolve()
                sources = _sources(
                    self.root,
                    coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
                    body_status="COMPLETE_BODY",
                )
                result = self._run(sources, "APPROVE_COMPLETE")
                terminal_id = str(result["terminal_decision_id"])
                final_directory = (
                    self.root
                    / TASK_ID
                    / "task_completion"
                    / "terminals"
                    / terminal_id
                )
                if target == "manifest":
                    path = final_directory / "research_task_terminal_manifest.json"
                    payload = copy.deepcopy(result["research_task_terminal_manifest"])
                    payload["researcher_id"] = "tampered-researcher"
                    path.write_bytes(_canonical_json_bytes(payload))
                elif target == "index":
                    path = final_directory / "artifact_index.json"
                    payload = json.loads(path.read_bytes())
                    payload["task_status"] = "FAILED"
                    path.write_bytes(_canonical_json_bytes(payload))
                else:
                    source_reference = result["research_task_terminal_manifest"][
                        "source_artifacts"
                    ][0]
                    path = self.root / source_reference["relative_path"]
                    path.write_bytes(b'{"tampered":true}\n')
                os.chmod(path, 0o600)
                with patch(
                    "pca_research_agent.task_completion.terminal._load_sources",
                    return_value=sources,
                ), self.assertRaises(ResearchTaskTerminalDecisionError):
                    self._workflow().store.load_manifest(
                        task_id=TASK_ID,
                        terminal_decision_id=terminal_id,
                        current_sources=False,
                    )

    def test_real_contract_ancestry_and_nonincreasing_predecessors_are_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            task_id = "e2q-real-contract-ancestry"
            base, parent, _, _, proposal, _ = _approved_parent(root, task_id)
            successor_payload = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )
            successor = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=4),
            ).persist(contract=successor_payload)

            self.assertTrue(
                _contract_descends_from(
                    root,
                    task_id=task_id,
                    descendant_contract_id=successor.delivery_scope_contract_id,
                    ancestor_contract_id=parent.delivery_scope_contract_id,
                )
            )
            self.assertFalse(
                _contract_descends_from(
                    root,
                    task_id=task_id,
                    descendant_contract_id=parent.delivery_scope_contract_id,
                    ancestor_contract_id=successor.delivery_scope_contract_id,
                )
            )
            packet = {
                "task_id": task_id,
                "delivery_scope_contract_id": successor.delivery_scope_contract_id,
                "delivery_scope_version": 2,
            }
            previous = {
                "delivery_scope_contract_id": parent.delivery_scope_contract_id,
                "delivery_scope_version": 1,
            }
            _validate_terminal_predecessor(packet, previous=previous, root=root)
            same_version = copy.deepcopy(previous)
            same_version["delivery_scope_version"] = 2
            with self.assertRaisesRegex(
                ResearchTaskTerminalDecisionError, "this or a later"
            ):
                _validate_terminal_predecessor(
                    packet,
                    previous=same_version,
                    root=root,
                )
            reverse = {
                "task_id": task_id,
                "delivery_scope_contract_id": parent.delivery_scope_contract_id,
                "delivery_scope_version": 3,
            }
            with self.assertRaisesRegex(
                ResearchTaskTerminalDecisionError, "not descended"
            ):
                _validate_terminal_predecessor(
                    reverse,
                    previous={
                        "delivery_scope_contract_id": successor.delivery_scope_contract_id,
                        "delivery_scope_version": 2,
                    },
                    root=root,
                )

    def test_terminal_outside_a_valid_current_pointer_chain_blocks_new_work(self) -> None:
        first = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
            matrix_suffix="a",
        )
        first_result = self._run(first, "APPROVE_COMPLETE")
        second = _sources(
            self.root,
            coverage_status="READY_FOR_COMPLETE_REPORT_WRITING",
            body_status="COMPLETE_BODY",
            matrix_suffix="b",
        )
        second.matrix.matrix["delivery_scope_contract_id"] = (
            "delivery_scope_contract_9999999999999999"
        )
        second.matrix.matrix["delivery_scope_version"] = 2
        second.matrix.matrix["coverage_epoch_id"] = "coverage_epoch_aaaaaaaaaaaaaaaa"
        second.epoch.epoch["delivery_scope_contract_id"] = (
            second.matrix.matrix["delivery_scope_contract_id"]
        )
        second.epoch.epoch["delivery_scope_version"] = 2
        second.epoch.epoch["coverage_epoch_id"] = second.matrix.matrix[
            "coverage_epoch_id"
        ]
        by_matrix = {
            str(first.matrix.matrix["coverage_matrix_id"]): first,
            str(second.matrix.matrix["coverage_matrix_id"]): second,
        }

        def load_by_matrix(*_args, **kwargs):
            return by_matrix[str(kwargs["coverage_matrix_id"])]

        workflow = self._workflow()
        with patch(
            "pca_research_agent.task_completion.terminal._load_sources",
            side_effect=load_by_matrix,
        ), patch(
            "pca_research_agent.task_completion.terminal._contract_descends_from",
            return_value=True,
        ):
            prepared = workflow.prepare(
                task_id=TASK_ID,
                coverage_matrix_id=str(second.matrix.matrix["coverage_matrix_id"]),
                report_workflow_id=REPORT_WORKFLOW_ID,
                report_result_id=REPORT_RESULT_ID,
            )
            with patch.object(
                workflow.store,
                "update_current",
                side_effect=RuntimeError("simulated pointer update failure"),
            ), self.assertRaisesRegex(RuntimeError, "pointer update failure"):
                workflow.decide(
                    task_id=TASK_ID,
                    workflow_id=str(prepared["workflow_id"]),
                    researcher_decision=_decision("APPROVE_COMPLETE"),
                )
            current = workflow.store.load_current(task_id=TASK_ID)
            self.assertEqual(
                current["current_terminal_decision_id"],
                first_result["terminal_decision_id"],
            )
            with self.assertRaisesRegex(
                ResearchTaskTerminalDecisionError,
                "orphan outside the current pointer chain",
            ):
                workflow.store.ensure_terminal_inventory_consistent(task_id=TASK_ID)

    def test_real_e2o_e2p_e2q_chain_completes_exact_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, _, _, matrix, _, _ = _complete_ready_matrix(Path(directory))
            writing = ResearchTaskReportWritingInputCapture(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).capture(
                task_id=matrix.matrix["task_id"],
                coverage_matrix_id=matrix.coverage_matrix_id,
            )
            report_workflow = ResearchTaskReportWorkflow(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=4),
            )
            submitted = report_workflow.submit_proposal(
                task_id=matrix.matrix["task_id"],
                report_writing_packet_id=writing.report_writing_packet_id,
                proposer_id="real-e2p-writer",
                report=_real_report(writing.packet),
            )
            report_workflow.finalize_review(
                task_id=matrix.matrix["task_id"],
                workflow_id=submitted["workflow_id"],
                scientific_review=_e2p_review(submitted["review_contract"]),
            )
            report_terminal = report_workflow.confirm_researcher_decision(
                task_id=matrix.matrix["task_id"],
                workflow_id=submitted["workflow_id"],
                researcher_decision=_e2p_decision(),
            )["research_task_report_manifest"]

            e2q = ResearchTaskTerminalDecisionWorkflow(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=5),
            )
            prepared = e2q.prepare(
                task_id=matrix.matrix["task_id"],
                coverage_matrix_id=matrix.coverage_matrix_id,
                report_workflow_id=report_terminal["workflow_id"],
                report_result_id=report_terminal["result_id"],
            )
            completed = e2q.decide(
                task_id=matrix.matrix["task_id"],
                workflow_id=prepared["workflow_id"],
                researcher_decision=_decision("APPROVE_COMPLETE"),
            )

            self.assertEqual(completed["status"], "COMPLETED")
            self.assertEqual(
                completed["research_task_terminal_manifest"][
                    "delivery_scope_contract_id"
                ],
                matrix.matrix["delivery_scope_contract_id"],
            )
            self.assertEqual(
                completed["research_task_terminal_manifest"]["report_artifact"],
                report_terminal["report_json_artifact"],
            )
