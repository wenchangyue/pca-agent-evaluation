from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from pca_research_agent.runtime.events import RunEvent, RunEventStore, RunStage, _event_id
from pca_research_agent.task_completion.coverage import (
    _artifact_reference,
    _canonical_json_bytes,
)
from pca_research_agent.task_completion.report_validation import (
    research_task_report_id,
)
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflow,
    ResearchTaskReportWorkflowError,
    _render_markdown,
)
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputBundle,
    ResearchTaskReportWritingInputStaleError,
)
from tests.unit.test_research_task_report_validation import TASK_ID, _packet, _report

NOW = datetime(2030, 1, 2, 0, 4, tzinfo=UTC)


def _source_bundle(root: Path, packet: dict) -> ResearchTaskReportWritingInputBundle:
    source_directory = root / TASK_ID / "source_fixture" / packet["report_writing_packet_id"]
    source_directory.mkdir(parents=True, mode=0o700)
    for directory in (root / TASK_ID, root / TASK_ID / "source_fixture", source_directory):
        os.chmod(directory, 0o700)

    packet_path = source_directory / "research_task_report_writing_packet.json"
    packet_content = _canonical_json_bytes(packet)
    packet_path.write_bytes(packet_content)
    os.chmod(packet_path, 0o600)

    index = {"schema_version": "fixture-1", "packet_id": packet["report_writing_packet_id"]}
    index_path = source_directory / "artifact_index.json"
    index_content = _canonical_json_bytes(index)
    index_path.write_bytes(index_content)
    os.chmod(index_path, 0o600)

    return ResearchTaskReportWritingInputBundle(
        packet=copy.deepcopy(packet),
        packet_artifact=_artifact_reference(
            artifact_type="research_task_report_writing_packet",
            relative_path=packet_path.relative_to(root).as_posix(),
            content=packet_content,
            media_type="application/json",
        ),
        artifact_index=index,
        artifact_index_artifact=_artifact_reference(
            artifact_type="research_task_report_writing_packet_artifact_index",
            relative_path=index_path.relative_to(root).as_posix(),
            content=index_content,
            media_type="application/json",
        ),
    )


def _review(contract: dict, action: str = "APPROVE", reviewer_id: str = "reviewer-b") -> dict:
    judgements = ["PASS"] * len(contract["required_dimensions"])
    if action == "REVISE":
        judgements[0] = "CONCERN"
    elif action == "BLOCK":
        judgements[0] = "BLOCK"
    return {
        "reviewer_id": reviewer_id,
        "independent_review": True,
        "action": action,
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": judgement,
                "rationale": f"Checked {dimension}.",
            }
            for dimension, judgement in zip(
                contract["required_dimensions"], judgements, strict=True
            )
        ],
        "review_reason": f"Independent review action: {action}.",
    }


def _decision(action: str = "APPROVE", researcher_id: str = "researcher-c") -> dict:
    confirmed = action == "APPROVE"
    return {
        "researcher_id": researcher_id,
        "action": action,
        "confirmed_exact_report_and_packet": confirmed,
        "confirmed_scope_and_source_fidelity": confirmed,
        "confirmed_claim_strength_and_inference_boundary": confirmed,
        "confirmed_numeric_citation_and_limitations": confirmed,
        "confirmed_no_causal_clinical_or_hypothesis_upgrade": confirmed,
        "confirmed_task_completion_remains_separate": confirmed,
        "decision_reason": f"Researcher decision: {action}.",
    }


class ResearchTaskReportWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name).resolve()
        self.packet = _packet()
        self.report = _report(self.packet)
        self.bundle = _source_bundle(self.root, self.packet)
        self.current = True

        def load_source(
            task_id: str, packet_id: str, require_current: bool
        ) -> ResearchTaskReportWritingInputBundle:
            self.assertEqual(task_id, TASK_ID)
            self.assertEqual(packet_id, self.bundle.report_writing_packet_id)
            if require_current and not self.current:
                raise ResearchTaskReportWritingInputStaleError("fixture drift")
            return self.bundle

        self.workflow = ResearchTaskReportWorkflow(
            self.root,
            now=lambda: NOW,
            source_loader=load_source,
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _submit(self, report: dict | None = None) -> dict:
        return self.workflow.submit_proposal(
            task_id=TASK_ID,
            report_writing_packet_id=self.bundle.report_writing_packet_id,
            proposer_id="writer-a",
            report=report or self.report,
        )

    def _approve(self, report: dict | None = None) -> dict:
        submitted = self._submit(report)
        reviewed = self.workflow.finalize_review(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            scientific_review=_review(submitted["review_contract"]),
        )
        self.assertEqual(
            reviewed["status"], "RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECISION_REQUIRED"
        )
        return self.workflow.confirm_researcher_decision(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            researcher_decision=_decision(),
        )

    def test_approved_flow_is_immutable_verifiable_and_does_not_complete_task(self) -> None:
        result = self._approve()
        manifest = result["research_task_report_manifest"]
        self.assertEqual(result["status"], "FULL_RESEARCH_TASK_REPORT_APPROVED")
        self.assertTrue(manifest["permissions"]["can_enter_e2q"])
        self.assertFalse(manifest["permissions"]["research_task_completed"])
        self.assertNotEqual(manifest["proposal_report_id"], manifest["final_report_id"])
        self.assertEqual(
            manifest["final_semantic_check"]["validation_mode"], "APPROVED_FINAL"
        )
        self.assertTrue(
            all(
                unit["review_status"] == "APPROVED"
                for unit in manifest["final_report"]["narrative_units"]
            )
        )
        loaded = self.workflow.store.verify_current_manifest(
            task_id=TASK_ID,
            workflow_id=manifest["workflow_id"],
            result_id=manifest["result_id"],
        )
        self.assertEqual(loaded, manifest)

        repeated = self.workflow.confirm_researcher_decision(
            task_id=TASK_ID,
            workflow_id=manifest["workflow_id"],
            researcher_decision=_decision(),
        )
        self.assertEqual(repeated["research_task_report_manifest"], manifest)
        stored_review = self.workflow.store.load_stage(
            task_id=TASK_ID,
            workflow_id=manifest["workflow_id"],
            artifact_type="research_task_report_independent_review",
        )
        repeated_review = self.workflow.finalize_review(
            task_id=TASK_ID,
            workflow_id=manifest["workflow_id"],
            scientific_review={
                field: stored_review[field]
                for field in (
                    "reviewer_id",
                    "independent_review",
                    "action",
                    "dimension_reviews",
                    "review_reason",
                )
            },
        )
        self.assertEqual(
            repeated_review["status"], "FULL_RESEARCH_TASK_REPORT_APPROVED"
        )
        self.current = False
        with self.assertRaisesRegex(
            ResearchTaskReportWorkflowError, "verified writing packet"
        ):
            self.workflow.confirm_researcher_decision(
                task_id=TASK_ID,
                workflow_id=manifest["workflow_id"],
                researcher_decision=_decision(),
            )
        self.current = True
        with self.assertRaisesRegex(
            ResearchTaskReportWorkflowError, "already has another decision"
        ):
            self.workflow.confirm_researcher_decision(
                task_id=TASK_ID,
                workflow_id=manifest["workflow_id"],
                researcher_decision=_decision(action="REJECT"),
            )

    def test_revise_blocks_terminal_and_revised_proposal_gets_new_workflow(self) -> None:
        submitted = self._submit()
        self.workflow.finalize_review(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            scientific_review=_review(submitted["review_contract"], action="REVISE"),
        )
        with self.assertRaisesRegex(
            ResearchTaskReportWorkflowError, "cannot be approved"
        ):
            self.workflow.confirm_researcher_decision(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                researcher_decision=_decision(),
            )
        blocked = self.workflow.confirm_researcher_decision(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            researcher_decision=_decision(action="REJECT"),
        )
        manifest = blocked["research_task_report_manifest"]
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertFalse(manifest["permissions"]["can_enter_e2q"])
        self.assertIsNone(manifest["final_report"])

        revised = copy.deepcopy(self.report)
        revised["generated_at_utc"] = "2030-01-02T00:03:30+00:00"
        revised["report_id"] = research_task_report_id(revised)
        replacement = self._submit(revised)
        self.assertNotEqual(replacement["workflow_id"], submitted["workflow_id"])

    def test_source_drift_and_stage_tampering_fail_closed(self) -> None:
        submitted = self._submit()
        self.current = False
        with self.assertRaisesRegex(
            ResearchTaskReportWorkflowError, "verified writing packet"
        ):
            self.workflow.finalize_review(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                scientific_review=_review(submitted["review_contract"]),
            )

        self.current = True
        proposal_path = self.workflow.store.stage_path(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            artifact_type="research_task_report_proposal",
        )
        proposal_path.write_bytes(b"{}")
        os.chmod(proposal_path, 0o600)
        with self.assertRaises(ResearchTaskReportWorkflowError):
            self.workflow.finalize_review(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                scientific_review=_review(submitted["review_contract"]),
            )

    def test_actor_independence_and_review_action_consistency_fail_closed(self) -> None:
        submitted = self._submit()
        unexpected = _review(submitted["review_contract"])
        unexpected["api_key"] = "must-not-be-ignored"
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "unexpected"):
            self.workflow.finalize_review(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                scientific_review=unexpected,
            )
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "independent review"):
            self.workflow.finalize_review(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                scientific_review=_review(
                    submitted["review_contract"], reviewer_id="writer-a"
                ),
            )

        inconsistent = _review(submitted["review_contract"])
        inconsistent["dimension_reviews"][0]["judgement"] = "CONCERN"
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "conflicts"):
            self.workflow.finalize_review(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                scientific_review=inconsistent,
            )

        self.workflow.finalize_review(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            scientific_review=_review(submitted["review_contract"]),
        )
        unexpected_decision = _decision()
        unexpected_decision["extra"] = True
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "unexpected"):
            self.workflow.confirm_researcher_decision(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                researcher_decision=unexpected_decision,
            )
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "researcher decision"):
            self.workflow.confirm_researcher_decision(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                researcher_decision=_decision(researcher_id="reviewer-b"),
            )

    def test_markdown_renderer_neutralizes_heading_injection(self) -> None:
        report = copy.deepcopy(self.report)
        report["title"] = "Report # forged heading"
        report["narrative_units"][0]["text"] = "Safe line\n# forged subsection"
        markdown = _render_markdown(report)
        self.assertIn("&#35; forged heading", markdown)
        self.assertIn("Safe line &#35; forged subsection", markdown)
        self.assertNotIn("\n# forged subsection", markdown)
        self.assertIn(f"Report ID: `{report['report_id']}`", markdown)
        self.assertIn(f"Task: `{TASK_ID}`", markdown)
        self.assertIn(
            f"Source writing packet: `{report['source_report_writing_packet_id']}`",
            markdown,
        )
        self.assertIn("E2q alone decides ResearchTask terminal status", markdown)
        self.assertIn("clinical recommendations remain closed", markdown)

        forged_identity = copy.deepcopy(report)
        forged_identity["report_id"] = "report`\n# forged"
        with self.assertRaisesRegex(
            ResearchTaskReportWorkflowError, "controlled scalar"
        ):
            _render_markdown(forged_identity)

    def test_terminal_output_tampering_and_unexpected_files_fail_closed(self) -> None:
        result = self._approve()
        manifest = result["research_task_report_manifest"]
        markdown_path = self.root / manifest["report_markdown_artifact"]["relative_path"]
        markdown_path.write_text("tampered\n", encoding="utf-8")
        os.chmod(markdown_path, 0o600)
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "integrity"):
            self.workflow.store.verify_current_manifest(
                task_id=TASK_ID,
                workflow_id=manifest["workflow_id"],
                result_id=manifest["result_id"],
            )

    def test_source_tampering_and_unsupported_stage_fail_closed(self) -> None:
        result = self._approve()
        manifest = result["research_task_report_manifest"]
        source_path = self.root / self.bundle.packet_artifact["relative_path"]
        source_path.write_bytes(b"{}")
        os.chmod(source_path, 0o600)
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "integrity"):
            self.workflow.store.verify_current_manifest(
                task_id=TASK_ID,
                workflow_id=manifest["workflow_id"],
                result_id=manifest["result_id"],
            )

        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "Unsupported"):
            self.workflow.store.write_stage(
                task_id=TASK_ID,
                workflow_id=manifest["workflow_id"],
                artifact_type="not_a_stage",
                payload={},
            )

    def test_terminal_parent_symlink_is_rejected_before_loading(self) -> None:
        result = self._approve()
        manifest = result["research_task_report_manifest"]
        workflow_directory = self.workflow.store.workflow_directory(
            TASK_ID, manifest["workflow_id"]
        )
        final_directory = workflow_directory / "final"
        relocated = workflow_directory / "relocated_final"
        final_directory.rename(relocated)
        final_directory.symlink_to(relocated, target_is_directory=True)
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "linked"):
            self.workflow.store.load_manifest(
                task_id=TASK_ID,
                workflow_id=manifest["workflow_id"],
                result_id=manifest["result_id"],
            )

    def test_rehashed_event_log_with_wrong_stage_hash_fails_closed(self) -> None:
        result = self._approve()
        manifest = result["research_task_report_manifest"]
        event_path = self.root / manifest["run_event_log_relative_path"]
        events = [json.loads(line) for line in event_path.read_text().splitlines()]
        previous_event_id = None
        for index, payload in enumerate(events):
            original = RunEvent.from_dict(payload)
            payload = original.to_dict()
            payload["previous_event_id"] = previous_event_id
            if payload["stage"] == RunStage.FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED:
                payload["payload_sha256"] = "f" * 64
            candidate = RunEvent(**{**payload, "event_id": ""})
            payload["event_id"] = _event_id(candidate)
            events[index] = payload
            previous_event_id = payload["event_id"]
        event_path.write_bytes(b"".join(_canonical_json_bytes(payload) for payload in events))
        os.chmod(event_path, 0o600)
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "does not bind"):
            self.workflow.store.verify_current_manifest(
                task_id=TASK_ID,
                workflow_id=manifest["workflow_id"],
                result_id=manifest["result_id"],
            )

    def test_dangling_stage_symlink_and_orphaned_staging_fail_closed(self) -> None:
        submitted = self._submit()
        review_path = self.workflow.store.stage_path(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            artifact_type="research_task_report_independent_review",
        )
        review_path.symlink_to(review_path.parent / "missing-review.json")
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "differs"):
            self.workflow.finalize_review(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                scientific_review=_review(submitted["review_contract"]),
            )

        review_path.unlink()
        self.workflow.finalize_review(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            scientific_review=_review(submitted["review_contract"]),
        )
        result = self.workflow.confirm_researcher_decision(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            researcher_decision=_decision(),
        )
        manifest = result["research_task_report_manifest"]
        final_parent = (
            self.workflow.store.workflow_directory(TASK_ID, submitted["workflow_id"])
            / "final"
        )
        orphan = final_parent / f".{manifest['result_id']}.crash"
        orphan.mkdir(mode=0o700)
        with self.assertRaisesRegex(ResearchTaskReportWorkflowError, "orphaned"):
            self.workflow.store.verify_current_manifest(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
                result_id=manifest["result_id"],
            )

        decision_events = [
            event
            for event in RunEventStore(self.root).events(
                task_id=TASK_ID,
                workflow_id=submitted["workflow_id"],
            )
            if event.stage is RunStage.RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED
        ]
        self.assertEqual(len(decision_events), 1)
        self.assertEqual(
            manifest["researcher_decided_at_utc"],
            decision_events[0].occurred_at_utc,
        )


if __name__ == "__main__":
    unittest.main()
