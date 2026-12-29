from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jsonschema

from pca_research_agent import mcp_server
from pca_research_agent.cli import main as cli_main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.replan_authoring import (
    ReplanAuthoringReadinessError,
    _canonical_json,
)
from pca_research_agent.planning.replan_decision import (
    ReplanResearcherDecisionCompiler,
    ReplanResearcherDecisionError,
    ReplanResearcherDecisionStore,
    replan_researcher_decision_from_payload,
)
from pca_research_agent.planning.replan_review import (
    ReplanReviewer,
    ReplanReviewPacketBuilder,
    ReplanReviewStore,
    replan_review_from_payload,
)
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from tests.unit.test_replan_review import (
    _approve_submission,
    _persist_candidate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _persist_approved_review(root: Path, task_id: str):
    registry, workflows, source_plan, candidate = _persist_candidate(root, task_id)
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
    review_bundle = ReplanReviewStore(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
    ).persist(packet=packet, review=review)
    return registry, workflows, source_plan, candidate, review_bundle


def _approval_payload(review_bundle) -> dict[str, object]:
    return {
        "action": "APPROVE_FOR_REPLANNER_VALIDATION",
        "researcher_id": "researcher-decision-maker",
        "decision_reason": (
            "I approve this exact bounded Capability reselection for final "
            "Replanner validation."
        ),
        "reviewed_full_source_and_candidate_plans": True,
        "reviewed_change_summary": True,
        "reviewed_selection_decisions": True,
        "confirms_capability_reselection_only": True,
        "confirms_scope_endpoints_dependencies_unchanged": True,
        "approved_experimental_capabilities": list(
            review_bundle.review.requested_experimental_approvals
        ),
    }


class ReplanResearcherDecisionTests(unittest.TestCase):
    def test_persist_wraps_hardening_error_and_validates_candidate_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            registry, workflows, _, _, review_bundle = _persist_approved_review(
                root, "replan-decision-write-hardening"
            )
            decision = replan_researcher_decision_from_payload(
                review_bundle=review_bundle,
                payload=_approval_payload(review_bundle),
            )
            store = ReplanResearcherDecisionStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            with (
                patch(
                    "pca_research_agent.planning.replan_decision._ensure_private_directory",
                    side_effect=ReplanAuthoringReadinessError(
                        "Synthetic unsafe decision directory"
                    ),
                ),
                self.assertRaisesRegex(
                    ReplanResearcherDecisionError,
                    "storage integrity check failed",
                ),
            ):
                store.persist(
                    review_bundle=review_bundle,
                    decision=decision,
                )

            with (
                patch(
                    "pca_research_agent.host_bridge.ReplanReviewStore.load",
                    return_value=review_bundle,
                ),
                patch(
                    "pca_research_agent.planning.replan_decision.ReplanReviewStore.verify_current",
                    return_value=review_bundle,
                ),
                patch(
                    "pca_research_agent.host_bridge.replan_researcher_decision_from_payload",
                    return_value=decision,
                ),
                patch(
                    "pca_research_agent.planning.replan_decision._ensure_private_directory",
                    side_effect=ReplanAuthoringReadinessError(
                        "Synthetic unsafe decision directory"
                    ),
                ),
            ):
                rejected = CodexHostBridge(
                    e2n_runs_root=root
                ).confirm_replan_researcher_decision(
                    review_bundle.task_id,
                    review_bundle.replan_review_id,
                    _approval_payload(review_bundle),
                )
            self.assertEqual(
                rejected["status"], "REPLAN_RESEARCHER_DECISION_REJECTED"
            )
            self.assertEqual(
                {
                    rejected[key]
                    for key in (
                        "can_author_plan",
                        "can_create_successor",
                        "can_approve_capability_substitution",
                        "can_change_delivery_scope",
                        "can_execute",
                        "can_complete_task",
                    )
                },
                {False},
            )

            forged = replace(decision, replan_candidate_id="../escape")
            with (
                patch.object(store._compiler, "verify", return_value=forged),
                patch(
                    "pca_research_agent.planning.replan_decision.ReplanReviewStore.verify_current",
                    return_value=review_bundle,
                ),
                self.assertRaisesRegex(
                    ReplanResearcherDecisionError, "candidate path identity"
                ),
            ):
                store.persist(
                    review_bundle=review_bundle,
                    decision=forged,
                )

    def test_legacy_v1_review_is_explicitly_admitted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-decision-legacy-review"
            registry, workflows, _, candidate = _persist_candidate(root, task_id)
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            submission = _approve_submission()
            review = ReplanReviewer().review(
                packet=packet,
                reviewer_id=str(submission["reviewer_id"]),
                overall_verdict=str(submission["overall_verdict"]),
                review_summary=str(submission["review_summary"]),
                dimension_reviews=submission["dimension_reviews"],
                schema_version="1.0.0",
            )
            review_bundle = ReplanReviewStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).persist(packet=packet, review=review)
            self.assertEqual(
                review.next_stage,
                "REPLAN_RESEARCHER_DECISION_NOT_IMPLEMENTED",
            )
            decision = replan_researcher_decision_from_payload(
                review_bundle=review_bundle,
                payload=_approval_payload(review_bundle),
            )
            self.assertEqual(
                decision.status, "REPLAN_SUCCESSOR_VALIDATION_REQUIRED"
            )
            self.assertEqual(decision.schema_version, "1.1.0")
            self.assertEqual(
                decision.next_stage, "REPLAN_SUCCESSOR_AUTHORIZATION"
            )
            compiler = ReplanResearcherDecisionCompiler()
            legacy = compiler.compile(
                review_bundle=review_bundle,
                schema_version="1.0.0",
                **_approval_payload(review_bundle),
            )
            self.assertEqual(
                legacy.next_stage,
                "REPLAN_SUCCESSOR_AUTHORIZATION_NOT_IMPLEMENTED",
            )
            store = ReplanResearcherDecisionStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            persisted = store.persist(
                review_bundle=review_bundle,
                decision=legacy,
            )
            self.assertEqual(store.verify_current(persisted).decision, legacy)

    def test_approval_is_immutable_unique_and_non_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-decision-positive"
            (
                registry,
                workflows,
                source_plan,
                candidate,
                review_bundle,
            ) = _persist_approved_review(root, task_id)
            payload = _approval_payload(review_bundle)
            compiler = ReplanResearcherDecisionCompiler()
            decision = replan_researcher_decision_from_payload(
                review_bundle=review_bundle, payload=payload
            )
            self.assertEqual(
                compiler.verify(
                    review_bundle=review_bundle, decision=decision
                ),
                decision,
            )

            def persist(_: int):
                return ReplanResearcherDecisionStore(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).persist(review_bundle=review_bundle, decision=decision)

            with ThreadPoolExecutor(max_workers=4) as executor:
                bundles = tuple(executor.map(persist, range(4)))
            self.assertEqual(
                {item.replan_researcher_decision_id for item in bundles},
                {decision.replan_researcher_decision_id},
            )
            store = ReplanResearcherDecisionStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            current = store.verify_current(bundles[0])
            repeated = store.decide(
                task_id=task_id,
                replan_review_id=review_bundle.replan_review_id,
                **payload,
            )
            self.assertEqual(current.artifact_index, repeated.artifact_index)
            self.assertEqual(
                current.decision.status,
                "REPLAN_SUCCESSOR_VALIDATION_REQUIRED",
            )
            self.assertEqual(
                current.decision.next_stage,
                "REPLAN_SUCCESSOR_AUTHORIZATION",
            )
            self.assertEqual(
                set(current.decision.authority_constraints.values()), {False}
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
            self.assertEqual(
                current.decision.replan_candidate_id,
                candidate.replan_candidate_id,
            )

            second_submission = _approve_submission()
            second_submission["reviewer_id"] = "second-independent-reviewer"
            second_review = replan_review_from_payload(
                packet=review_bundle.packet,
                payload=second_submission,
            )
            second_review_bundle = ReplanReviewStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).persist(packet=review_bundle.packet, review=second_review)
            second_decision = replan_researcher_decision_from_payload(
                review_bundle=second_review_bundle,
                payload=_approval_payload(second_review_bundle),
            )
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "Candidate already has"
            ):
                store.persist(
                    review_bundle=second_review_bundle,
                    decision=second_decision,
                )

            for schema_name, schema_payload in (
                (
                    "replan_researcher_decision.schema.json",
                    current.decision.to_dict(),
                ),
                (
                    "replan_researcher_decision_artifact_index.schema.json",
                    current.artifact_index,
                ),
            ):
                schema = json.loads(
                    (PROJECT_ROOT / "schemas" / schema_name).read_text()
                )
                jsonschema.validate(schema_payload, schema)

    def test_independence_attestations_and_approvals_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, _, review_bundle = _persist_approved_review(
                root, "replan-decision-boundaries"
            )
            author = _approval_payload(review_bundle)
            author["researcher_id"] = "  CANDIDATE-author  "
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "must differ"
            ):
                replan_researcher_decision_from_payload(
                    review_bundle=review_bundle, payload=author
                )

            fullwidth_reviewer = _approval_payload(review_bundle)
            fullwidth_reviewer["researcher_id"] = "ｉｎｄｅｐｅｎｄｅｎｔ－ｒｅｖｉｅｗｅｒ"
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "must differ"
            ):
                replan_researcher_decision_from_payload(
                    review_bundle=review_bundle, payload=fullwidth_reviewer
                )

            zero_width_author = _approval_payload(review_bundle)
            zero_width_author["researcher_id"] = "candidate\u200b-author"
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "must differ"
            ):
                replan_researcher_decision_from_payload(
                    review_bundle=review_bundle, payload=zero_width_author
                )

            unattested = _approval_payload(review_bundle)
            unattested["reviewed_change_summary"] = False
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "every researcher attestation"
            ):
                replan_researcher_decision_from_payload(
                    review_bundle=review_bundle, payload=unattested
                )

            missing_approval = _approval_payload(review_bundle)
            missing_approval["approved_experimental_capabilities"] = []
            if review_bundle.review.requested_experimental_approvals:
                with self.assertRaisesRegex(
                    ReplanResearcherDecisionError, "exactly match"
                ):
                    replan_researcher_decision_from_payload(
                        review_bundle=review_bundle, payload=missing_approval
                    )

            malformed = _approval_payload(review_bundle)
            malformed["reviewed_change_summary"] = "true"
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "must be a boolean"
            ):
                replan_researcher_decision_from_payload(
                    review_bundle=review_bundle, payload=malformed
                )

    def test_revision_rejection_and_conflicting_second_decision(self) -> None:
        for action, status in (
            (
                "REQUEST_CANDIDATE_REVISION",
                "REPLAN_CANDIDATE_REVISION_REQUIRED",
            ),
            ("REJECT_CANDIDATE", "REPLAN_CANDIDATE_REJECTED"),
        ):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                registry, workflows, _, _, review_bundle = (
                    _persist_approved_review(root, f"replan-{action.lower()}")
                )
                payload = _approval_payload(review_bundle)
                payload["action"] = action
                payload["approved_experimental_capabilities"] = []
                decision = replan_researcher_decision_from_payload(
                    review_bundle=review_bundle, payload=payload
                )
                store = ReplanResearcherDecisionStore(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                )
                first = store.persist(
                    review_bundle=review_bundle, decision=decision
                )
                self.assertEqual(first.decision.status, status)
                self.assertEqual(
                    set(first.decision.authority_constraints.values()), {False}
                )

                conflict_payload = dict(payload)
                conflict_payload["decision_reason"] = "A conflicting final decision."
                conflicting = replan_researcher_decision_from_payload(
                    review_bundle=review_bundle, payload=conflict_payload
                )
                with self.assertRaisesRegex(
                    ReplanResearcherDecisionError, "different final"
                ):
                    store.persist(
                        review_bundle=review_bundle, decision=conflicting
                    )

                grant = dict(payload)
                grant["approved_experimental_capabilities"] = ["fake@1.0.0"]
                with self.assertRaisesRegex(
                    ReplanResearcherDecisionError, "cannot grant"
                ):
                    replan_researcher_decision_from_payload(
                        review_bundle=review_bundle, payload=grant
                    )

    def test_historical_load_survives_stale_source_but_current_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-decision-historical"
            registry, workflows, source_plan, _, review_bundle = (
                _persist_approved_review(root, task_id)
            )
            store = ReplanResearcherDecisionStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            persisted = store.decide(
                task_id=task_id,
                replan_review_id=review_bundle.replan_review_id,
                **_approval_payload(review_bundle),
            )
            PlanExecutionStore(root).start_attempt(
                plan=source_plan,
                work_node_id=source_plan.nodes[0].work_node_id,
            )
            self.assertEqual(
                store.load(
                    task_id=task_id,
                    replan_candidate_id=(
                        persisted.decision.replan_candidate_id
                    ),
                ),
                persisted,
            )
            with self.assertRaises(ReplanResearcherDecisionError):
                store.verify_current(persisted)

    def test_inventory_hardlink_and_content_tampering_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-decision-inventory"
            registry, workflows, _, _, review_bundle = _persist_approved_review(
                root, task_id
            )
            store = ReplanResearcherDecisionStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            bundle = store.decide(
                task_id=task_id,
                replan_review_id=review_bundle.replan_review_id,
                **_approval_payload(review_bundle),
            )
            target = (
                root
                / task_id
                / "replan_authoring"
                / "decisions"
                / bundle.decision.replan_candidate_id
            )
            (target / "unexpected.json").write_text("{}\n")
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "unindexed or missing"
            ):
                store.load(
                    task_id=task_id,
                    replan_candidate_id=bundle.decision.replan_candidate_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-decision-hardlink"
            registry, workflows, _, _, review_bundle = _persist_approved_review(
                root, task_id
            )
            store = ReplanResearcherDecisionStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            bundle = store.decide(
                task_id=task_id,
                replan_review_id=review_bundle.replan_review_id,
                **_approval_payload(review_bundle),
            )
            decision_path = root / bundle.decision_artifact["relative_path"]
            os.link(decision_path, root / "decision-hardlink.json")
            with self.assertRaisesRegex(
                ReplanResearcherDecisionError, "storage integrity check failed"
            ):
                store.load(
                    task_id=task_id,
                    replan_candidate_id=bundle.decision.replan_candidate_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-decision-tamper"
            registry, workflows, _, _, review_bundle = _persist_approved_review(
                root, task_id
            )
            store = ReplanResearcherDecisionStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            bundle = store.decide(
                task_id=task_id,
                replan_review_id=review_bundle.replan_review_id,
                **_approval_payload(review_bundle),
            )
            decision_path = root / bundle.decision_artifact["relative_path"]
            payload = json.loads(decision_path.read_text())
            payload["decision_reason"] = "Tampered after persistence."
            decision_path.write_bytes(_canonical_json(payload) + b"\n")
            with self.assertRaises(ReplanResearcherDecisionError):
                store.load(
                    task_id=task_id,
                    replan_candidate_id=bundle.decision.replan_candidate_id,
                )

    def test_host_cli_and_mcp_contracts(self) -> None:
        decision = SimpleNamespace(
            status="REPLAN_SUCCESSOR_VALIDATION_REQUIRED",
            replan_candidate_id="replan_candidate_0123456789abcdef0123",
            replan_review_id="replan_review_0123456789abcdef0123",
            action="APPROVE_FOR_REPLANNER_VALIDATION",
            approved_experimental_capabilities=(),
            next_stage="REPLAN_SUCCESSOR_AUTHORIZATION",
        )
        review_bundle = SimpleNamespace()
        persisted = SimpleNamespace(
            replan_researcher_decision_id=(
                "replan_decision_0123456789abcdef0123"
            ),
            decision_artifact={"artifact_type": "replan_researcher_decision"},
            artifact_index_artifact={"artifact_type": "decision_index"},
        )
        submission = {
            "action": "APPROVE_FOR_REPLANNER_VALIDATION",
            "researcher_id": "researcher",
        }
        with (
            patch(
                "pca_research_agent.host_bridge.ReplanReviewStore.load",
                return_value=review_bundle,
            ),
            patch(
                "pca_research_agent.host_bridge.ReplanReviewStore.verify_current",
                return_value=review_bundle,
            ),
            patch(
                "pca_research_agent.host_bridge.replan_researcher_decision_from_payload",
                return_value=decision,
            ),
            patch(
                "pca_research_agent.host_bridge.ReplanResearcherDecisionStore.persist",
                return_value=persisted,
            ),
            patch(
                "pca_research_agent.host_bridge.ReplanResearcherDecisionStore.verify_current",
                return_value=persisted,
            ),
        ):
            result = CodexHostBridge(
                e2n_runs_root=Path("runs")
            ).confirm_replan_researcher_decision(
                "decision-task",
                decision.replan_review_id,
                submission,
            )
        self.assertEqual(
            result["status"], "REPLAN_SUCCESSOR_VALIDATION_REQUIRED"
        )
        self.assertEqual(
            {result[key] for key in (
                "can_author_plan",
                "can_create_successor",
                "can_approve_capability_substitution",
                "can_change_delivery_scope",
                "can_execute",
                "can_complete_task",
            )},
            {False},
        )

        expected = {"status": "REPLAN_CANDIDATE_REJECTED"}
        with tempfile.TemporaryDirectory() as temp_dir:
            decision_file = Path(temp_dir) / "decision.json"
            decision_file.write_text(json.dumps(submission))
            with patch(
                "pca_research_agent.cli.CodexHostBridge"
            ) as bridge:
                bridge.return_value.confirm_replan_researcher_decision.return_value = (
                    expected
                )
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    exit_code = cli_main(
                        [
                            "decide-replan-candidate",
                            "--task-id",
                            "decision-task",
                            "--replan-review-id",
                            decision.replan_review_id,
                            "--decision-file",
                            str(decision_file),
                            "--compact",
                        ]
                    )
            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(stdout.getvalue()), expected)
            bridge.return_value.confirm_replan_researcher_decision.assert_called_once_with(
                "decision-task",
                decision.replan_review_id,
                submission,
            )

        with patch.object(
            mcp_server.bridge,
            "confirm_replan_researcher_decision",
            return_value=expected,
        ) as bridge_method:
            self.assertEqual(
                mcp_server.confirm_replan_researcher_decision(
                    "decision-task",
                    decision.replan_review_id,
                    submission,
                ),
                expected,
            )
        bridge_method.assert_called_once_with(
            "decision-task", decision.replan_review_id, submission
        )


if __name__ == "__main__":
    unittest.main()
