from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator

from pca_research_agent.runtime.events import (
    RunEventError,
    RunEventOutcome,
    RunEventStore,
    RunStage,
    RunStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RunEventStoreTests(unittest.TestCase):
    def test_injected_clock_is_normalized_to_utc_and_must_be_aware(self) -> None:
        with TemporaryDirectory() as temp_directory:
            root = Path(temp_directory) / "runs"
            event, _ = RunEventStore(
                root,
                now=lambda: datetime(
                    2026,
                    8,
                    3,
                    8,
                    0,
                    tzinfo=timezone(-timedelta(hours=4)),
                ),
            ).append(
                task_id="event-clock",
                workflow_id="relevance_clock_1111111111111111",
                stage=RunStage.CITATION_VERIFIED,
                outcome=RunEventOutcome.PASS,
                idempotency_key="clock:aware",
                payload_sha256="1" * 64,
            )
            self.assertEqual(event.occurred_at_utc, "2026-08-03T12:00:00+00:00")

            with self.assertRaisesRegex(RunEventError, "aware"):
                RunEventStore(
                    root,
                    now=lambda: datetime(2026, 8, 3, 12, 0),  # noqa: DTZ001
                ).append(
                    task_id="event-naive-clock",
                    workflow_id="relevance_clock_2222222222222222",
                    stage=RunStage.CITATION_VERIFIED,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key="clock:naive",
                    payload_sha256="2" * 64,
                )

    def test_delivery_scope_progression_reaches_approved(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            stages = (
                RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED,
                RunStage.DELIVERY_SCOPE_PROPOSED,
                RunStage.DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED,
                RunStage.DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED,
                RunStage.RESEARCHER_DELIVERY_SCOPE_DECIDED,
                RunStage.APPROVED,
            )
            for index, stage in enumerate(stages, start=1):
                _, state = store.append(
                    task_id="delivery-scope-events",
                    workflow_id="delivery_scope_approval_1111111111111111",
                    stage=stage,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key=f"delivery-scope:{index}",
                    payload_sha256=f"{index:064x}",
                )
            self.assertEqual(state.status, RunStatus.APPROVED)
            self.assertEqual(state.event_count, 6)

    def test_integrated_research_report_progression_reaches_approved(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            stages = (
                RunStage.INTEGRATED_REPORT_ASSEMBLY_SOURCES_VERIFIED,
                RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED,
                RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_CHECKED,
                RunStage.INTEGRATED_RESEARCH_REPORT_REVIEWED,
                RunStage.RESEARCHER_INTEGRATED_RESEARCH_REPORT_DECIDED,
                RunStage.APPROVED,
            )
            for index, stage in enumerate(stages, start=1):
                _, state = store.append(
                    task_id="integrated-report-events",
                    workflow_id=(
                        "integrated_research_report_assembly_1111111111111111"
                    ),
                    stage=stage,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key=f"integrated-report:{index}",
                    payload_sha256=f"{index:064x}",
                )
            self.assertEqual(state.status, RunStatus.APPROVED)
            self.assertEqual(state.event_count, 6)

    def test_combined_research_report_progression_reaches_approved(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            stages = (
                RunStage.COMBINED_REPORT_ASSEMBLY_SOURCES_VERIFIED,
                RunStage.COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED,
                RunStage.COMBINED_RESEARCH_REPORT_DRAFT_CHECKED,
                RunStage.COMBINED_RESEARCH_REPORT_REVIEWED,
                RunStage.RESEARCHER_COMBINED_RESEARCH_REPORT_DECIDED,
                RunStage.APPROVED,
            )
            for index, stage in enumerate(stages, start=1):
                _, state = store.append(
                    task_id="combined-report-events",
                    workflow_id=("combined_research_report_assembly_1111111111111111"),
                    stage=stage,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key=f"combined-report:{index}",
                    payload_sha256=f"{index:064x}",
                )
            self.assertEqual(state.status, RunStatus.APPROVED)
            self.assertEqual(state.event_count, 6)

    def test_analysis_result_report_consumption_progression_reaches_approved(
        self,
    ) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            stages = (
                RunStage.ANALYSIS_RESULT_LEDGER_SNAPSHOT_VERIFIED,
                RunStage.ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED,
                RunStage.ANALYSIS_RESULT_REPORT_BLOCK_CHECKED,
                RunStage.ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED,
                RunStage.RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED,
                RunStage.APPROVED,
            )
            for index, stage in enumerate(stages, start=1):
                _, state = store.append(
                    task_id="analysis-result-report-events",
                    workflow_id="analysis_result_consumption_1111111111111111",
                    stage=stage,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key=f"analysis-result-report:{index}",
                    payload_sha256=f"{index:064x}",
                )
            self.assertEqual(state.status, RunStatus.APPROVED)
            self.assertEqual(state.event_count, 6)

    def test_analysis_result_admission_progression_reaches_approved(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            stages = (
                RunStage.ANALYSIS_RESULT_SOURCE_VERIFIED,
                RunStage.ANALYSIS_RESULT_CLAIM_PROPOSED,
                RunStage.ANALYSIS_RESULT_ADMISSION_CHECKED,
                RunStage.ANALYSIS_RESULT_ADMISSION_REVIEWED,
                RunStage.RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED,
                RunStage.APPROVED,
            )
            for index, stage in enumerate(stages, start=1):
                _, state = store.append(
                    task_id="analysis-result-events",
                    workflow_id="analysis_result_admission_1111111111111111",
                    stage=stage,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key=f"analysis-result:{index}",
                    payload_sha256=f"{index:064x}",
                )
            self.assertEqual(state.status, RunStatus.APPROVED)
            self.assertEqual(state.event_count, 6)

    def test_valid_progression_derives_terminal_state(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            stages = (
                RunStage.CITATION_VERIFIED,
                RunStage.ABSTRACT_FETCHED,
                RunStage.RELEVANCE_PROPOSED,
                RunStage.DETERMINISTIC_CHECKED,
                RunStage.SCIENTIFIC_REVIEWED,
                RunStage.APPROVED,
            )
            for index, stage in enumerate(stages, start=1):
                event, state = store.append(
                    task_id="event-valid",
                    workflow_id="relevance_1111111111111111",
                    stage=stage,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key=f"valid:{index}",
                    payload_sha256=f"{index:064x}",
                )
                self.assertEqual(event.sequence, index)
            self.assertEqual(state.status, RunStatus.APPROVED)
            self.assertEqual(state.current_stage, RunStage.APPROVED)
            self.assertEqual(state.event_count, 6)
            self.assertEqual(
                len(
                    store.events(
                        task_id="event-valid",
                        workflow_id="relevance_1111111111111111",
                    )
                ),
                6,
            )

    def test_failed_attempt_is_recorded_without_advancing(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            task_id = "event-failed-attempt"
            workflow_id = "relevance_2222222222222222"
            store.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.CITATION_VERIFIED,
                outcome=RunEventOutcome.PASS,
                idempotency_key="failed:1",
                payload_sha256="1" * 64,
            )
            store.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.ABSTRACT_FETCHED,
                outcome=RunEventOutcome.FAIL,
                idempotency_key="failed:abstract",
                payload_sha256="2" * 64,
                error_code="ABSTRACT_VALIDATION_FAILED",
            )
            state = store.state(task_id=task_id, workflow_id=workflow_id)
            self.assertEqual(state.current_stage, RunStage.CITATION_VERIFIED)
            self.assertEqual(state.event_count, 2)

            _, state = store.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.ABSTRACT_FETCHED,
                outcome=RunEventOutcome.PASS,
                idempotency_key="failed:abstract-corrected",
                payload_sha256="3" * 64,
            )
            self.assertEqual(state.current_stage, RunStage.ABSTRACT_FETCHED)
            self.assertEqual(state.event_count, 3)

    def test_repeated_idempotency_key_returns_existing_event(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            arguments = {
                "task_id": "event-idempotent",
                "workflow_id": "relevance_3333333333333333",
                "stage": RunStage.CITATION_VERIFIED,
                "outcome": RunEventOutcome.PASS,
                "idempotency_key": "idempotent:citation",
                "payload_sha256": "a" * 64,
            }
            first, first_state = store.append(**arguments)
            second, second_state = store.append(**arguments)
            self.assertEqual(first, second)
            self.assertEqual(first_state, second_state)
            self.assertEqual(second_state.event_count, 1)

    def test_idempotency_key_conflict_and_invalid_transition_are_rejected(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = RunEventStore(Path(temp_directory) / "runs")
            task_id = "event-conflict"
            workflow_id = "relevance_4444444444444444"
            store.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.CITATION_VERIFIED,
                outcome=RunEventOutcome.PASS,
                idempotency_key="conflict:key",
                payload_sha256="b" * 64,
            )
            with self.assertRaisesRegex(RunEventError, "different event content"):
                store.append(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    stage=RunStage.CITATION_VERIFIED,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key="conflict:key",
                    payload_sha256="c" * 64,
                )
            with self.assertRaisesRegex(RunEventError, "cannot follow"):
                store.append(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    stage=RunStage.RELEVANCE_PROPOSED,
                    outcome=RunEventOutcome.PASS,
                    idempotency_key="conflict:skip",
                    payload_sha256="d" * 64,
                )

    def test_hash_chain_tampering_is_detected(self) -> None:
        with TemporaryDirectory() as temp_directory:
            root = Path(temp_directory) / "runs"
            store = RunEventStore(root)
            task_id = "event-tamper"
            workflow_id = "relevance_5555555555555555"
            store.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.CITATION_VERIFIED,
                outcome=RunEventOutcome.PASS,
                idempotency_key="tamper:citation",
                payload_sha256="e" * 64,
            )
            path = root / task_id / "workflows" / workflow_id / "events.jsonl"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["payload_sha256"] = "f" * 64
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RunEventError, "content hash"):
                store.events(task_id=task_id, workflow_id=workflow_id)

    def test_events_validate_against_json_schema_and_private_permissions(self) -> None:
        with TemporaryDirectory() as temp_directory:
            root = Path(temp_directory) / "runs"
            store = RunEventStore(root)
            event, _ = store.append(
                task_id="event-schema",
                workflow_id="relevance_6666666666666666",
                stage=RunStage.CITATION_VERIFIED,
                outcome=RunEventOutcome.PASS,
                idempotency_key="schema:citation",
                payload_sha256="1" * 64,
            )
            schema = json.loads(
                (PROJECT_ROOT / "schemas" / "run_event.schema.json").read_text(encoding="utf-8")
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(event.to_dict())
            log_path = (
                root / "event-schema" / "workflows" / "relevance_6666666666666666" / "events.jsonl"
            )
            self.assertEqual(log_path.stat().st_mode & 0o077, 0)


if __name__ == "__main__":
    unittest.main()
