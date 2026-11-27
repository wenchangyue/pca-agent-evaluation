from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import jsonschema

from pca_research_agent import mcp_server
from pca_research_agent.cli import main as cli_main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.replan_authoring import _canonical_json
from pca_research_agent.planning.replan_candidate import (
    ReplanCandidateCompiler,
    ReplanCandidateStore,
)
from pca_research_agent.planning.replan_review import (
    REPLAN_REVIEW_DIMENSIONS,
    ReplanReviewer,
    ReplanReviewError,
    ReplanReviewPacketBuilder,
    ReplanReviewStore,
    replan_review_from_payload,
)
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from tests.unit.test_replan_candidate import (
    _alternative_selection,
    _candidate_source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _persist_candidate(root: Path, task_id: str):
    registry, workflows, source_plan, readiness = _candidate_source(
        root, task_id=task_id
    )
    candidate = ReplanCandidateCompiler(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
    ).compile(
        task_id=task_id,
        replan_authoring_readiness_id=readiness.replan_authoring_readiness_id,
        selections=_alternative_selection(source_plan),
        authored_by="candidate-author",
        proposal_reason="Change only the exact Capability version.",
    )
    bundle = ReplanCandidateStore(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
    ).persist(candidate)
    return registry, workflows, source_plan, bundle


def _dimension_reviews(verdict: str = "PASS") -> list[dict[str, object]]:
    return [
        {
            "dimension": dimension,
            "verdict": verdict,
            "rationale": f"Independently assessed {dimension} against both graphs.",
            "affected_work_node_ids": [],
        }
        for dimension in REPLAN_REVIEW_DIMENSIONS
    ]


def _approve_submission() -> dict[str, object]:
    return {
        "reviewer_id": "independent-reviewer",
        "overall_verdict": "APPROVE",
        "review_summary": "All fixed review dimensions pass for this bounded change.",
        "dimension_reviews": _dimension_reviews(),
        "critical_issues": [],
        "revision_instructions": [],
    }


class ReplanReviewTests(unittest.TestCase):
    def test_approve_review_is_immutable_and_cannot_create_successor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-review-positive"
            registry, workflows, source_plan, candidate = _persist_candidate(
                root, task_id
            )
            builder = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            packet = builder.build(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            self.assertEqual(
                packet["review_dimensions"], list(REPLAN_REVIEW_DIMENSIONS)
            )
            self.assertEqual(packet["schema_version"], "1.1.0")
            self.assertEqual(packet["candidate_schema_version"], "1.1.0")
            self.assertEqual(
                packet["candidate_next_stage"],
                "REPLAN_INDEPENDENT_REVIEW",
            )
            self.assertFalse(packet["legacy_candidate_admitted_for_review"])
            self.assertEqual(packet["source_plan"], source_plan.to_dict())
            self.assertEqual(
                packet["fresh_candidate_plan"],
                candidate.candidate.fresh_candidate_plan.to_dict(),
            )
            self.assertEqual(
                packet["replan_authoring_readiness_id"],
                candidate.candidate.replan_authoring_readiness_id,
            )
            self.assertEqual(
                packet["selection_policy_registry_sha256"],
                candidate.candidate.selection_policy_registry_sha256,
            )
            self.assertEqual(
                packet["playbook_registry_sha256"],
                candidate.candidate.playbook_registry_sha256,
            )
            review = replan_review_from_payload(
                packet=packet, payload=_approve_submission()
            )
            def persist(_: int):
                return ReplanReviewStore(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).persist(packet=packet, review=review)

            with ThreadPoolExecutor(max_workers=4) as executor:
                bundles = tuple(executor.map(persist, range(4)))
            self.assertEqual(
                {item.replan_review_id for item in bundles},
                {review.replan_review_id},
            )
            persisted = bundles[0]
            store = ReplanReviewStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            repeated = store.persist(packet=packet, review=review)
            current = store.verify_current(persisted)

            self.assertEqual(persisted.artifact_index, repeated.artifact_index)
            self.assertEqual(current.review.status, "RESEARCHER_REPLAN_DECISION_REQUIRED")
            self.assertEqual(
                current.review.next_stage,
                "REPLAN_RESEARCHER_DECISION",
            )
            self.assertEqual(current.review.schema_version, "1.1.0")
            self.assertEqual(set(current.review.authority_constraints.values()), {False})
            self.assertEqual(
                current.review.requested_experimental_approvals,
                candidate.candidate.requested_experimental_approvals,
            )
            self.assertEqual(
                ResearchPlanStore(root).plans(task_id=task_id), (source_plan,)
            )
            self.assertEqual(
                ResearchPlanStore(root).children(
                    task_id=task_id, plan_id=source_plan.plan_id
                ),
                (),
            )

            for schema_name, payload in (
                ("replan_review_packet.schema.json", packet),
                ("replan_review.schema.json", review.to_dict()),
                (
                    "replan_review_artifact_index.schema.json",
                    persisted.artifact_index,
                ),
            ):
                schema = json.loads(
                    (PROJECT_ROOT / "schemas" / schema_name).read_text()
                )
                jsonschema.validate(payload, schema)

    def test_reviewer_independence_and_verdict_consistency_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            registry, workflows, _, candidate = _persist_candidate(
                root, "replan-review-boundaries"
            )
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=candidate.task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            same_author = _approve_submission()
            same_author["reviewer_id"] = "  CANDIDATE-author  "
            with self.assertRaisesRegex(ReplanReviewError, "independent"):
                replan_review_from_payload(packet=packet, payload=same_author)

            fullwidth_author = _approve_submission()
            fullwidth_author["reviewer_id"] = "ｃａｎｄｉｄａｔｅ－ａｕｔｈｏｒ"
            with self.assertRaisesRegex(ReplanReviewError, "independent"):
                replan_review_from_payload(
                    packet=packet, payload=fullwidth_author
                )

            zero_width_author = _approve_submission()
            zero_width_author["reviewer_id"] = "candidate\u200b-author"
            with self.assertRaisesRegex(ReplanReviewError, "independent"):
                replan_review_from_payload(
                    packet=packet, payload=zero_width_author
                )

            inconsistent = _approve_submission()
            inconsistent["dimension_reviews"] = _dimension_reviews("REVISE")
            with self.assertRaisesRegex(ReplanReviewError, "APPROVE requires"):
                replan_review_from_payload(packet=packet, payload=inconsistent)

            unknown_node = _approve_submission()
            unknown_node["dimension_reviews"][0]["affected_work_node_ids"] = [
                "unknown-work-node"
            ]
            with self.assertRaisesRegex(ReplanReviewError, "unknown"):
                replan_review_from_payload(packet=packet, payload=unknown_node)

            tampered_packet = dict(packet)
            tampered_packet["replan_review_packet_id"] = (
                "replan_review_packet_0123456789abcdef0123"
            )
            with self.assertRaisesRegex(ReplanReviewError, "content identity"):
                replan_review_from_payload(
                    packet=tampered_packet, payload=_approve_submission()
                )

            malformed_packet = dict(packet)
            malformed_packet["source_plan"] = {}
            malformed_packet["replan_review_packet_id"] = (
                "replan_review_packet_0123456789abcdef0123"
            )
            with self.assertRaises(ReplanReviewError):
                replan_review_from_payload(
                    packet=malformed_packet, payload=_approve_submission()
                )

    def test_revise_and_block_routes_remain_non_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            registry, workflows, _, candidate = _persist_candidate(
                root, "replan-review-routes"
            )
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=candidate.task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            revise_dimensions = _dimension_reviews()
            revise_dimensions[2]["verdict"] = "REVISE"
            revised = ReplanReviewer().review(
                packet=packet,
                reviewer_id="revision-reviewer",
                overall_verdict="REVISE",
                review_summary="One applicability point requires revision.",
                dimension_reviews=revise_dimensions,
                revision_instructions=["Replace the unsupported applicability rationale."],
            )
            self.assertEqual(revised.status, "REPLAN_CANDIDATE_REVISION_REQUIRED")
            self.assertEqual(set(revised.authority_constraints.values()), {False})

            with self.assertRaisesRegex(ReplanReviewError, "non-critical"):
                ReplanReviewer().review(
                    packet=packet,
                    reviewer_id="critical-revision-reviewer",
                    overall_verdict="REVISE",
                    review_summary="Critical issues cannot take the revision route.",
                    dimension_reviews=revise_dimensions,
                    critical_issues=["This issue must block the candidate."],
                    revision_instructions=["Do not route this as a normal revision."],
                )

            block_dimensions = _dimension_reviews()
            block_dimensions[4]["verdict"] = "BLOCK"
            blocked = ReplanReviewer().review(
                packet=packet,
                reviewer_id="blocking-reviewer",
                overall_verdict="BLOCK",
                review_summary="The experimental approval boundary is unsafe.",
                dimension_reviews=block_dimensions,
                critical_issues=["The proposed change would imply an ungranted approval."],
            )
            self.assertEqual(blocked.status, "REPLAN_CANDIDATE_BLOCKED")
            self.assertEqual(set(blocked.authority_constraints.values()), {False})

    def test_historical_load_survives_stale_head_but_current_verify_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-review-historical"
            registry, workflows, source_plan, candidate = _persist_candidate(
                root, task_id
            )
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            review = replan_review_from_payload(
                packet=packet, payload=_approve_submission()
            )
            store = ReplanReviewStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            persisted = store.persist(packet=packet, review=review)
            PlanExecutionStore(root).start_attempt(
                plan=source_plan,
                work_node_id=source_plan.nodes[0].work_node_id,
            )
            self.assertEqual(
                store.load(task_id=task_id, replan_review_id=review.replan_review_id),
                persisted,
            )
            with self.assertRaises(ReplanReviewError):
                store.verify_current(persisted)

    def test_extra_file_and_hardlink_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-review-inventory"
            registry, workflows, _, candidate = _persist_candidate(root, task_id)
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            review = replan_review_from_payload(
                packet=packet, payload=_approve_submission()
            )
            store = ReplanReviewStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            bundle = store.persist(packet=packet, review=review)
            bundle_root = root / task_id / "replan_authoring" / "reviews" / bundle.replan_review_id
            (bundle_root / "unexpected.json").write_text("{}\n")
            with self.assertRaisesRegex(ReplanReviewError, "unindexed or missing"):
                store.load(task_id=task_id, replan_review_id=bundle.replan_review_id)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-review-hardlink"
            registry, workflows, _, candidate = _persist_candidate(root, task_id)
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            review = replan_review_from_payload(
                packet=packet, payload=_approve_submission()
            )
            store = ReplanReviewStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            bundle = store.persist(packet=packet, review=review)
            review_path = root / bundle.review_artifact["relative_path"]
            os.link(review_path, root / "review-hardlink.json")
            with self.assertRaisesRegex(
                ReplanReviewError, "storage integrity check failed"
            ):
                store.load(task_id=task_id, replan_review_id=bundle.replan_review_id)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-review-timestamp"
            registry, workflows, _, candidate = _persist_candidate(root, task_id)
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            review = replan_review_from_payload(
                packet=packet, payload=_approve_submission()
            )
            store = ReplanReviewStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            bundle = store.persist(packet=packet, review=review)
            index_path = root / bundle.artifact_index_artifact["relative_path"]
            index = json.loads(index_path.read_text())
            index["persisted_at_utc"] = "not-a-date"
            index_path.write_bytes(_canonical_json(index) + b"\n")
            with self.assertRaises(ReplanReviewError):
                store.load(task_id=task_id, replan_review_id=bundle.replan_review_id)

    def test_host_cli_and_mcp_contracts(self) -> None:
        denied = {
            "status": "REPLAN_REVIEW_PACKET_READY",
            "can_create_successor": False,
        }
        with patch(
            "pca_research_agent.host_bridge.ReplanReviewPacketBuilder.build",
            side_effect=ReplanReviewError("Synthetic stale candidate"),
        ):
            rejected = CodexHostBridge(
                e2n_runs_root=Path("/tmp/replan-review-host")
            ).prepare_replan_review(
                "replan-review-host",
                "replan_candidate_0123456789abcdef0123",
            )
        self.assertEqual(rejected["status"], "REPLAN_REVIEW_PACKET_REJECTED")
        self.assertEqual(
            {rejected[key] for key in rejected if key.startswith("can_")}, {False}
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            review_path = Path(temp_dir) / "review.json"
            submission = _approve_submission()
            review_path.write_text(json.dumps(submission))
            with patch("pca_research_agent.cli.CodexHostBridge") as bridge, redirect_stdout(
                io.StringIO()
            ) as stdout:
                bridge.return_value.submit_replan_review.return_value = {
                    "status": "RESEARCHER_REPLAN_DECISION_REQUIRED"
                }
                exit_code = cli_main(
                    [
                        "submit-replan-review",
                        "--task-id", "replan-review-cli",
                        "--replan-candidate-id", "replan_candidate_0123456789abcdef0123",
                        "--review-file", str(review_path),
                        "--runs-root", str(Path(temp_dir) / "runs"),
                        "--compact",
                    ]
                )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            json.loads(stdout.getvalue())["status"],
            "RESEARCHER_REPLAN_DECISION_REQUIRED",
        )

        with patch.object(mcp_server, "bridge") as bridge:
            bridge.prepare_replan_review.return_value = denied
            result = mcp_server.prepare_replan_review(
                "replan-review-mcp", "replan_candidate_0123456789abcdef0123"
            )
        self.assertEqual(result, denied)
        bridge.prepare_replan_review.assert_called_once()


if __name__ == "__main__":
    unittest.main()
