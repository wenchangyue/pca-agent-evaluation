from __future__ import annotations

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jsonschema

from pca_research_agent import mcp_server
from pca_research_agent.analysis.registry import AnalysisWorkflowRegistryError
from pca_research_agent.cli import main as cli_main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.replan_decision import (
    ReplanResearcherDecisionStore,
)
from pca_research_agent.planning.replan_successor import (
    ReplanSuccessorAuthorizationError,
    ReplanSuccessorAuthorizer,
)
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from tests.unit.test_replan_decision import (
    _approval_payload,
    _persist_approved_review,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _approved_chain(root: Path, task_id: str):
    registry, workflows, source, candidate, review = _persist_approved_review(
        root, task_id
    )
    decision = ReplanResearcherDecisionStore(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
    ).decide(
        task_id=task_id,
        replan_review_id=review.replan_review_id,
        **_approval_payload(review),
    )
    return registry, workflows, source, candidate, review, decision


class ReplanSuccessorAuthorizationTests(unittest.TestCase):
    def test_host_cli_and_mcp_expose_only_the_unique_successor_gate(self) -> None:
        plan = SimpleNamespace(
            parent_plan_id="plan_0123456789abcdef",
            plan_id="plan_fedcba9876543210",
            plan_version=2,
            plan_series_id="series_0123456789abcdef",
        )
        authorization = {
            "replan_authorization_id": (
                "replan_authorization_0123456789abcdef0123"
            ),
            "replan_candidate_id": "replan_candidate_0123456789abcdef0123",
            "replan_review_id": "replan_review_0123456789abcdef0123",
            "replan_researcher_decision_id": (
                "replan_decision_0123456789abcdef0123"
            ),
            "approved_experimental_capabilities": ["pca.test@0.2.0"],
        }
        result = SimpleNamespace(
            plan=plan,
            replan_authorization=authorization,
            plan_artifact={"artifact_type": "research_plan_graph"},
            recovered_existing_successor=False,
        )
        with patch(
            "pca_research_agent.host_bridge.ReplanSuccessorAuthorizer.authorize",
            return_value=result,
        ):
            response = CodexHostBridge(
                e2n_runs_root=Path("runs")
            ).authorize_replan_successor(
                "successor-entry",
                authorization["replan_candidate_id"],
                authorization["replan_researcher_decision_id"],
            )
        self.assertEqual(response["status"], "REPLAN_SUCCESSOR_AUTHORIZED")
        self.assertTrue(response["can_execute"])
        self.assertEqual(
            {
                response[key]
                for key in (
                    "can_author_plan",
                    "can_create_successor",
                    "can_approve_capability_substitution",
                    "can_change_delivery_scope",
                    "can_complete_task",
                )
            },
            {False},
        )
        with patch(
            "pca_research_agent.host_bridge.ReplanSuccessorAuthorizer.authorize",
            side_effect=ReplanSuccessorAuthorizationError(
                "Synthetic authorization failure"
            ),
        ):
            rejected = CodexHostBridge(
                e2n_runs_root=Path("runs")
            ).authorize_replan_successor(
                "successor-entry",
                authorization["replan_candidate_id"],
                authorization["replan_researcher_decision_id"],
            )
        self.assertEqual(
            rejected["status"], "REPLAN_SUCCESSOR_AUTHORIZATION_REJECTED"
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

        expected = {"status": "REPLAN_SUCCESSOR_AUTHORIZED"}
        with patch("pca_research_agent.cli.CodexHostBridge") as bridge:
            bridge.return_value.authorize_replan_successor.return_value = expected
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = cli_main(
                    [
                        "authorize-replan-successor",
                        "--task-id",
                        "successor-entry",
                        "--replan-candidate-id",
                        authorization["replan_candidate_id"],
                        "--replan-researcher-decision-id",
                        authorization["replan_researcher_decision_id"],
                        "--compact",
                    ]
                )
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), expected)
        bridge.return_value.authorize_replan_successor.assert_called_once_with(
            "successor-entry",
            authorization["replan_candidate_id"],
            authorization["replan_researcher_decision_id"],
        )

        with patch.object(
            mcp_server.bridge,
            "authorize_replan_successor",
            return_value=expected,
        ) as bridge_method:
            self.assertEqual(
                mcp_server.authorize_replan_successor(
                    "successor-entry",
                    authorization["replan_candidate_id"],
                    authorization["replan_researcher_decision_id"],
                ),
                expected,
            )
        bridge_method.assert_called_once_with(
            "successor-entry",
            authorization["replan_candidate_id"],
            authorization["replan_researcher_decision_id"],
        )

    def test_exact_approval_creates_one_v4_successor_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-successor-positive"
            registry, workflows, source, candidate, review, decision = (
                _approved_chain(root, task_id)
            )
            source_path = (
                root
                / task_id
                / "plans"
                / source.plan_id
                / "research_plan_graph.json"
            )
            source_before = source_path.read_bytes()

            def authorize(_: int):
                return ReplanSuccessorAuthorizer(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).authorize(
                    task_id=task_id,
                    replan_candidate_id=candidate.replan_candidate_id,
                    replan_researcher_decision_id=(
                        decision.replan_researcher_decision_id
                    ),
                )

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = tuple(executor.map(authorize, range(4)))

            self.assertEqual({item.plan.plan_id for item in results}, {results[0].plan.plan_id})
            result = results[0]
            plan = result.plan
            self.assertEqual(plan.schema_version, "4.0.0")
            self.assertEqual(plan.parent_plan_id, source.plan_id)
            self.assertEqual(plan.parent_plan_version, source.plan_version)
            self.assertEqual(plan.status.value, "READY")
            self.assertEqual(plan.next_stage, "EXECUTION")
            self.assertTrue(plan.can_execute)
            self.assertEqual(plan.warnings, ())
            self.assertEqual(
                plan.replan_authorization,
                result.replan_authorization,
            )
            authorization = result.replan_authorization
            self.assertEqual(
                authorization["replan_candidate_id"],
                candidate.replan_candidate_id,
            )
            self.assertEqual(
                authorization["replan_review_id"], review.replan_review_id
            )
            self.assertEqual(
                authorization["replan_researcher_decision_id"],
                decision.replan_researcher_decision_id,
            )
            self.assertEqual(
                authorization["approved_experimental_capabilities"],
                list(decision.decision.approved_experimental_capabilities),
            )
            self.assertEqual(source_path.read_bytes(), source_before)
            store = ResearchPlanStore(root)
            self.assertEqual(
                store.children(task_id=task_id, plan_id=source.plan_id),
                (plan,),
            )
            self.assertEqual(
                store.artifact_reference(task_id=task_id, plan_id=plan.plan_id),
                result.plan_artifact,
            )
            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "research_plan_graph_v4.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(plan.to_dict(), schema)

    def test_non_approval_and_wrong_decision_identity_create_no_child(self) -> None:
        for action in ("REQUEST_CANDIDATE_REVISION", "REJECT_CANDIDATE"):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                task_id = f"successor-{action.lower()}"
                registry, workflows, source, candidate, review = (
                    _persist_approved_review(root, task_id)
                )
                payload = _approval_payload(review)
                payload["action"] = action
                payload["approved_experimental_capabilities"] = []
                decision = ReplanResearcherDecisionStore(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).decide(
                    task_id=task_id,
                    replan_review_id=review.replan_review_id,
                    **payload,
                )
                authorizer = ReplanSuccessorAuthorizer(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                )
                with self.assertRaisesRegex(
                    ReplanSuccessorAuthorizationError, "approved"
                ):
                    authorizer.authorize(
                        task_id=task_id,
                        replan_candidate_id=candidate.replan_candidate_id,
                        replan_researcher_decision_id=(
                            decision.replan_researcher_decision_id
                        ),
                    )
                self.assertEqual(
                    ResearchPlanStore(root).children(
                        task_id=task_id, plan_id=source.plan_id
                    ),
                    (),
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "successor-wrong-decision-id"
            registry, workflows, source, candidate, _, _ = _approved_chain(
                root, task_id
            )
            with self.assertRaisesRegex(
                ReplanSuccessorAuthorizationError, "approved"
            ):
                ReplanSuccessorAuthorizer(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).authorize(
                    task_id=task_id,
                    replan_candidate_id=candidate.replan_candidate_id,
                    replan_researcher_decision_id=(
                        "replan_decision_0123456789abcdef0123"
                    ),
                )
            self.assertEqual(
                ResearchPlanStore(root).children(
                    task_id=task_id, plan_id=source.plan_id
                ),
                (),
            )

    def test_source_event_drift_after_decision_fails_before_plan_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "successor-event-drift"
            registry, workflows, source, candidate, _, decision = _approved_chain(
                root, task_id
            )
            PlanExecutionStore(root).start_attempt(
                plan=source,
                work_node_id=source.nodes[0].work_node_id,
            )
            with self.assertRaises(ReplanSuccessorAuthorizationError):
                ReplanSuccessorAuthorizer(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).authorize(
                    task_id=task_id,
                    replan_candidate_id=candidate.replan_candidate_id,
                    replan_researcher_decision_id=(
                        decision.replan_researcher_decision_id
                    ),
                )
            self.assertEqual(
                ResearchPlanStore(root).children(
                    task_id=task_id, plan_id=source.plan_id
                ),
                (),
            )

    def test_recovery_revalidates_current_workflow_registration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "successor-recovery-runtime-drift"
            registry, workflows, source, candidate, _, decision = _approved_chain(
                root, task_id
            )
            authorizer = ReplanSuccessorAuthorizer(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            first = authorizer.authorize(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
                replan_researcher_decision_id=(
                    decision.replan_researcher_decision_id
                ),
            )
            with (
                patch.object(
                    workflows,
                    "by_capability",
                    side_effect=AnalysisWorkflowRegistryError(
                        "Synthetic withdrawn workflow"
                    ),
                ),
                self.assertRaises(ReplanSuccessorAuthorizationError),
            ):
                authorizer.authorize(
                    task_id=task_id,
                    replan_candidate_id=candidate.replan_candidate_id,
                    replan_researcher_decision_id=(
                        decision.replan_researcher_decision_id
                    ),
                )
            self.assertEqual(
                ResearchPlanStore(root).children(
                    task_id=task_id,
                    plan_id=source.plan_id,
                ),
                (first.plan,),
            )

    def test_upstream_artifact_tampering_invalidates_persisted_successor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "successor-upstream-tamper"
            registry, workflows, _, candidate, _, decision = _approved_chain(
                root, task_id
            )
            result = ReplanSuccessorAuthorizer(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).authorize(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
                replan_researcher_decision_id=(
                    decision.replan_researcher_decision_id
                ),
            )
            decision_path = (
                root
                / result.replan_authorization["decision_artifact"][
                    "relative_path"
                ]
            )
            decision_path.write_bytes(decision_path.read_bytes() + b" ")
            with self.assertRaisesRegex(
                ResearchPlanStoreError, "Artifact failed integrity"
            ):
                ResearchPlanStore(root).load(
                    task_id=task_id,
                    plan_id=result.plan.plan_id,
                )


if __name__ == "__main__":
    unittest.main()
