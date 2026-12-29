from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.runtime.events import RunEventStore, RunStage
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalError,
    DeliveryScopeApprovalStore,
    DeliveryScopeApprovalWorkflow,
)
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
)
from pca_research_agent.task_completion.store import DeliveryScopeContractStore
from tests.unit.test_delivery_scope_contract import (
    FIXED_NOW,
    _persist_sources_and_plan,
    _proposal,
)

REVIEW_DIMENSIONS = (
    "RESEARCH_SCOPE_COVERAGE",
    "DELIVERY_ITEM_COMPLETENESS",
    "ACCEPTANCE_CRITERIA_TESTABILITY",
    "ROOT_PLAN_ALIGNMENT",
    "TIMING_AND_CHANGE_DISCLOSURE",
    "SAFETY_AND_PERMISSION_BOUNDARIES",
)
APPROVAL_NOW = FIXED_NOW + timedelta(minutes=2)


def _persist_contract(root: Path, task_id: str):
    bundle, graph, plan = _persist_sources_and_plan(root, task_id)
    contract = DeliveryScopeContractCompiler(
        root,
        now=lambda: FIXED_NOW,
    ).compile_initial(
        task_id=task_id,
        decomposition_bundle_id=bundle.decomposition_bundle_id,
        proposal=_proposal(graph, plan),
    )
    stored = DeliveryScopeContractStore(
        root,
        now=lambda: FIXED_NOW + timedelta(minutes=1),
    ).persist(contract=contract)
    return stored


def _review(
    action: str = "APPROVE",
    *,
    reviewer_id: str = "independent-scope-reviewer",
) -> dict[str, object]:
    judgement = {
        "APPROVE": "PASS",
        "REVISE": "CONCERN",
        "BLOCK": "BLOCK",
    }[action]
    return {
        "reviewer_id": reviewer_id,
        "independent_review": True,
        "action": action,
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": judgement,
                "rationale": f"{dimension} was independently checked.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "review_reason": f"Independent reviewer action: {action}.",
    }


def _decision(
    action: str = "APPROVE",
    *,
    researcher_id: str = "delivery-scope-researcher",
) -> dict[str, object]:
    positive = action == "APPROVE"
    return {
        "researcher_id": researcher_id,
        "action": action,
        "confirmed_scope_and_exclusions": positive,
        "confirmed_delivery_and_acceptance_criteria": positive,
        "confirmed_timing_and_change_disclosure": positive,
        "confirmed_e2n_only_not_task_completion": positive,
        "decision_reason": f"Researcher action: {action}.",
    }


def _workflow(root: Path) -> DeliveryScopeApprovalWorkflow:
    return DeliveryScopeApprovalWorkflow(root, now=lambda: APPROVAL_NOW)


class DeliveryScopeApprovalWorkflowTests(unittest.TestCase):
    def test_new_matching_root_blocks_unfinished_approval_but_not_historical_terminal(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-root-drift-before")
            plan_store = ResearchPlanStore(root)
            original = plan_store.load(
                task_id=contract_bundle.task_id,
                plan_id=str(contract_bundle.contract["root_plan_id"]),
            )
            plan_store.persist(replace(original, plan_id="plan_1111111111111111"))

            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "root selection is inconsistent",
            ):
                _workflow(root).prepare(
                    task_id=contract_bundle.task_id,
                    delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-root-drift-after")
            workflow = _workflow(root)
            prepared = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            workflow.finalize_review(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(),
            )
            terminal = workflow.confirm_researcher_decision(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                researcher_decision=_decision(),
            )
            plan_store = ResearchPlanStore(root)
            original = plan_store.load(
                task_id=contract_bundle.task_id,
                plan_id=str(contract_bundle.contract["root_plan_id"]),
            )
            plan_store.persist(replace(original, plan_id="plan_2222222222222222"))

            loaded = DeliveryScopeApprovalStore(root).load_manifest(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                approval_id=terminal["approval_id"],
            )
            replayed = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            self.assertEqual(loaded, terminal["approval_manifest"])
            self.assertEqual(replayed["status"], "DELIVERY_SCOPE_APPROVED")
            self.assertEqual(
                replayed["approval_manifest"],
                terminal["approval_manifest"],
            )

    def test_approved_terminal_binds_six_events_without_mutating_proposal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-approval-positive")
            workflow = _workflow(root)

            prepared = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            reviewed = workflow.finalize_review(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(),
            )
            result = workflow.confirm_researcher_decision(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                researcher_decision=_decision(),
            )

            self.assertEqual(
                prepared["status"],
                "DELIVERY_SCOPE_INDEPENDENT_REVIEW_REQUIRED",
            )
            self.assertEqual(
                reviewed["status"],
                "RESEARCHER_DELIVERY_SCOPE_DECISION_REQUIRED",
            )
            self.assertEqual(result["status"], "DELIVERY_SCOPE_APPROVED")
            self.assertTrue(result["can_enter_e2o"])
            self.assertFalse(result["can_mark_research_task_complete"])
            permissions = result["approval_manifest"]["permissions"]
            self.assertTrue(permissions["can_enter_e2o"])
            self.assertFalse(permissions["plan_execution_coverage_approved"])
            self.assertFalse(permissions["full_research_task_report_authorized"])
            self.assertFalse(permissions["research_task_completed"])
            self.assertFalse(permissions["hypothesis_validated"])
            self.assertFalse(permissions["causal_conclusion_authorized"])
            self.assertFalse(permissions["clinical_utility_authorized"])
            self.assertFalse(permissions["clinical_recommendation_authorized"])
            self.assertEqual(
                result["approval_manifest"]["proposal_contract_status"],
                "PROPOSED",
            )
            loaded_contract = DeliveryScopeContractStore(root).load(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            self.assertEqual(loaded_contract.contract["status"], "PROPOSED")
            self.assertIsNone(loaded_contract.contract["approved_by"])
            events = RunEventStore(root).events(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED,
                    RunStage.DELIVERY_SCOPE_PROPOSED,
                    RunStage.DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED,
                    RunStage.DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED,
                    RunStage.RESEARCHER_DELIVERY_SCOPE_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "another decision",
            ):
                workflow.confirm_researcher_decision(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision("REJECT"),
                )

    def test_researcher_can_reject_an_approved_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-researcher-reject")
            workflow = _workflow(root)
            prepared = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            workflow.finalize_review(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(),
            )

            result = workflow.confirm_researcher_decision(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                researcher_decision=_decision("REJECT"),
            )

            self.assertEqual(result["status"], "BLOCKED")
            self.assertFalse(result["can_enter_e2o"])
            self.assertEqual(
                result["approval_manifest"]["review_action"],
                "APPROVE",
            )
            self.assertEqual(
                result["approval_manifest"]["researcher_action"],
                "REJECT",
            )

    def test_reviewer_revise_or_block_cannot_be_overridden(self) -> None:
        for reviewer_action in ("REVISE", "BLOCK"):
            with self.subTest(reviewer_action=reviewer_action), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                contract_bundle = _persist_contract(
                    root,
                    f"scope-reviewer-{reviewer_action.lower()}",
                )
                workflow = _workflow(root)
                prepared = workflow.prepare(
                    task_id=contract_bundle.task_id,
                    delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
                )
                workflow.finalize_review(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    scientific_review=_review(reviewer_action),
                )

                with self.assertRaisesRegex(
                    DeliveryScopeApprovalError,
                    "cannot approve",
                ):
                    workflow.confirm_researcher_decision(
                        task_id=contract_bundle.task_id,
                        workflow_id=prepared["workflow_id"],
                        researcher_decision=_decision("APPROVE"),
                    )
                blocked = workflow.confirm_researcher_decision(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision("REJECT"),
                )
                self.assertEqual(blocked["status"], "BLOCKED")
                self.assertEqual(
                    blocked["approval_manifest"]["review_action"],
                    reviewer_action,
                )

    def test_proposer_reviewer_and_researcher_must_be_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-distinct-roles")
            workflow = _workflow(root)
            prepared = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "not independent",
            ):
                workflow.finalize_review(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    scientific_review=_review(
                        reviewer_id="delivery-scope-proposer",
                    ),
                )

            workflow.finalize_review(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(),
            )
            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "must differ",
            ):
                workflow.confirm_researcher_decision(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision(
                        researcher_id="independent-scope-reviewer",
                    ),
                )

    def test_stage_and_terminal_tampering_fail_closed(self) -> None:
        for target_kind in (
            "contract",
            "stage",
            "manifest",
            "index",
            "extra",
            "file_mode",
            "directory_mode",
            "hardlink",
            "symlink",
        ):
            with self.subTest(target_kind=target_kind), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                contract_bundle = _persist_contract(root, f"scope-tamper-{target_kind}")
                workflow = _workflow(root)
                prepared = workflow.prepare(
                    task_id=contract_bundle.task_id,
                    delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
                )
                workflow.finalize_review(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    scientific_review=_review(),
                )
                result = workflow.confirm_researcher_decision(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision(),
                )
                store = DeliveryScopeApprovalStore(root)
                workflow_dir = store.workflow_directory(
                    contract_bundle.task_id,
                    prepared["workflow_id"],
                )
                final_dir = workflow_dir / "final" / result["approval_id"]
                if target_kind == "contract":
                    path = root / result["approval_manifest"]["contract_artifact"][
                        "relative_path"
                    ]
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    payload["change_reason"] = "Forged contract reason."
                    path.write_text(
                        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
                        encoding="utf-8",
                    )
                elif target_kind == "stage":
                    path = workflow_dir / "research_task_delivery_scope_independent_review.json"
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    payload["review_reason"] = "Forged review."
                    path.write_text(
                        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
                        encoding="utf-8",
                    )
                elif target_kind == "manifest":
                    path = final_dir / "delivery_scope_approval_manifest.json"
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    payload["permissions"]["can_enter_e2o"] = False
                    path.write_text(
                        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
                        encoding="utf-8",
                    )
                elif target_kind == "index":
                    path = final_dir / "artifact_index.json"
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    payload["terminal_status"] = "BLOCKED"
                    path.write_text(
                        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
                        encoding="utf-8",
                    )
                elif target_kind == "extra":
                    (final_dir / "unindexed.json").write_text("{}\n", encoding="utf-8")
                elif target_kind == "file_mode":
                    os.chmod(final_dir / "artifact_index.json", 0o644)
                elif target_kind == "directory_mode":
                    os.chmod(final_dir, 0o755)
                elif target_kind == "hardlink":
                    path = final_dir / "artifact_index.json"
                    outside = root / "outside-index.json"
                    outside.write_bytes(path.read_bytes())
                    path.unlink()
                    os.link(outside, path)
                else:
                    path = final_dir / "artifact_index.json"
                    outside = root / "outside-index.json"
                    outside.write_bytes(path.read_bytes())
                    path.unlink()
                    os.symlink(outside, path)

                with self.assertRaises(DeliveryScopeApprovalError):
                    store.load_manifest(
                        task_id=contract_bundle.task_id,
                        workflow_id=prepared["workflow_id"],
                        approval_id=result["approval_id"],
                    )

    def test_review_action_must_match_every_dimension_judgement(self) -> None:
        cases = (
            ("APPROVE", 0, "CONCERN"),
            ("APPROVE", 0, "BLOCK"),
            ("REVISE", None, "PASS"),
            ("BLOCK", None, "CONCERN"),
        )
        for action, index, judgement in cases:
            with self.subTest(action=action, judgement=judgement), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                contract_bundle = _persist_contract(
                    root,
                    f"scope-review-matrix-{action.lower()}-{judgement.lower()}",
                )
                workflow = _workflow(root)
                prepared = workflow.prepare(
                    task_id=contract_bundle.task_id,
                    delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
                )
                review = _review(action)
                targets = (
                    review["dimension_reviews"]
                    if index is None
                    else [review["dimension_reviews"][index]]
                )
                for dimension_review in targets:
                    dimension_review["judgement"] = judgement
                with self.assertRaisesRegex(
                    DeliveryScopeApprovalError,
                    "conflicts",
                ):
                    workflow.finalize_review(
                        task_id=contract_bundle.task_id,
                        workflow_id=prepared["workflow_id"],
                        scientific_review=review,
                    )

    def test_non_object_review_dimension_fails_with_domain_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-review-malformed")
            workflow = _workflow(root)
            prepared = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            review = _review()
            review["dimension_reviews"].append("not-an-object")
            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "dimensions are incomplete",
            ):
                workflow.finalize_review(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    scientific_review=review,
                )

    def test_invalid_path_identities_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = DeliveryScopeApprovalStore(Path(temp_dir))
            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "Invalid delivery-scope approval identity",
            ):
                store.workflow_directory(
                    "../escape",
                    "delivery_scope_approval_1111111111111111",
                )
            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "Invalid delivery-scope approval identity",
            ):
                store.workflow_directory("valid-task", "invalid-workflow")
            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "Invalid delivery-scope approval result identity",
            ):
                store.load_manifest(
                    task_id="valid-task",
                    workflow_id="delivery_scope_approval_1111111111111111",
                    approval_id="../invalid-result",
                )

    def test_prepare_is_idempotent_before_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-prepare-idempotent")
            workflow = _workflow(root)
            first = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            second = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            self.assertEqual(first["approval_packet"], second["approval_packet"])
            self.assertEqual(second["run_state"]["event_count"], 3)

    def test_review_and_decision_cannot_precede_prior_stage(self) -> None:
        base = datetime(2026, 8, 3, 12, 2, tzinfo=UTC)
        for case in ("review", "decision"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                contract_bundle = _persist_contract(root, f"scope-time-{case}")
                values = iter(
                    [
                        base,
                        base,
                        base,
                        base,
                        base - timedelta(seconds=1) if case == "review" else base,
                        base,
                        base - timedelta(seconds=1),
                    ]
                )
                workflow = DeliveryScopeApprovalWorkflow(
                    root,
                    now=lambda values=values: next(values),
                )
                prepared = workflow.prepare(
                    task_id=contract_bundle.task_id,
                    delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
                )
                if case == "review":
                    with self.assertRaisesRegex(
                        DeliveryScopeApprovalError,
                        "review precedes",
                    ):
                        workflow.finalize_review(
                            task_id=contract_bundle.task_id,
                            workflow_id=prepared["workflow_id"],
                            scientific_review=_review(),
                        )
                    continue
                workflow.finalize_review(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    scientific_review=_review(),
                )
                with self.assertRaisesRegex(
                    DeliveryScopeApprovalError,
                    "decision precedes",
                ):
                    workflow.confirm_researcher_decision(
                        task_id=contract_bundle.task_id,
                        workflow_id=prepared["workflow_id"],
                        researcher_decision=_decision(),
                    )

    def test_manifest_before_terminal_event_is_recoverable_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-terminal-recovery")
            workflow = _workflow(root)
            prepared = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            workflow.finalize_review(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(),
            )
            original_append = workflow._events.append

            def interrupted_append(**kwargs):
                if kwargs["stage"] is RunStage.APPROVED:
                    raise RuntimeError("simulated terminal-event interruption")
                return original_append(**kwargs)

            with (
                patch.object(
                    workflow._events,
                    "append",
                    side_effect=interrupted_append,
                ),
                self.assertRaisesRegex(RuntimeError, "interruption"),
            ):
                workflow.confirm_researcher_decision(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision(),
                )

            recovered = workflow.confirm_researcher_decision(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                researcher_decision=_decision(),
            )
            repeated = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )

            self.assertEqual(recovered["status"], "DELIVERY_SCOPE_APPROVED")
            self.assertEqual(repeated["approval_manifest"], recovered["approval_manifest"])
            self.assertEqual(repeated["run_state"]["event_count"], 6)

    def test_recovery_rejects_forged_researcher_decision_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract_bundle = _persist_contract(root, "scope-terminal-time-forgery")
            workflow = _workflow(root)
            prepared = workflow.prepare(
                task_id=contract_bundle.task_id,
                delivery_scope_contract_id=contract_bundle.delivery_scope_contract_id,
            )
            workflow.finalize_review(
                task_id=contract_bundle.task_id,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(),
            )
            original_append = workflow._events.append

            def interrupted_append(**kwargs):
                if kwargs["stage"] is RunStage.APPROVED:
                    raise RuntimeError("simulated terminal-event interruption")
                return original_append(**kwargs)

            with (
                patch.object(
                    workflow._events,
                    "append",
                    side_effect=interrupted_append,
                ),
                self.assertRaisesRegex(RuntimeError, "interruption"),
            ):
                workflow.confirm_researcher_decision(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision(),
                )

            store = DeliveryScopeApprovalStore(root)
            workflow_dir = store.workflow_directory(
                contract_bundle.task_id,
                prepared["workflow_id"],
            )
            final_root = workflow_dir / "final"
            approval_dir = next(path for path in final_root.iterdir() if path.is_dir())
            manifest_path = approval_dir / "delivery_scope_approval_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            forged_time = (
                datetime.fromisoformat(manifest["researcher_decided_at_utc"])
                + timedelta(minutes=1)
            ).isoformat()
            manifest["researcher_decided_at_utc"] = forged_time
            manifest["approved_at_utc"] = forged_time
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                DeliveryScopeApprovalError,
                "timestamp differs",
            ):
                workflow.confirm_researcher_decision(
                    task_id=contract_bundle.task_id,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision(),
                )
