from __future__ import annotations

import copy
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier

from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalWorkflow,
)
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
    _contract_id,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)
from pca_research_agent.task_completion.versioning import (
    DeliveryScopeContractVersionCompiler,
    DeliveryScopeContractVersionError,
)
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_delivery_scope_contract import (
    _persist_sources_and_plan,
    _proposal,
)


def _approved_parent(root: Path, task_id: str):
    base = datetime.now(UTC)
    bundle, graph, plan = _persist_sources_and_plan(root, task_id)
    proposal = _proposal(graph, plan)
    contract = DeliveryScopeContractCompiler(
        root,
        now=lambda: base,
    ).compile_initial(
        task_id=task_id,
        decomposition_bundle_id=bundle.decomposition_bundle_id,
        proposal=proposal,
    )
    parent = DeliveryScopeContractStore(
        root,
        now=lambda: base + timedelta(seconds=1),
    ).persist(contract=contract)
    approval = DeliveryScopeApprovalWorkflow(
        root,
        now=lambda: base + timedelta(seconds=2),
    )
    prepared = approval.prepare(
        task_id=task_id,
        delivery_scope_contract_id=parent.delivery_scope_contract_id,
    )
    approval.finalize_review(
        task_id=task_id,
        workflow_id=prepared["workflow_id"],
        scientific_review=_review(),
    )
    terminal = approval.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=prepared["workflow_id"],
        researcher_decision=_decision(),
    )
    return base, parent, graph, plan, proposal, terminal


def _reduction(proposal: dict[str, object]) -> dict[str, object]:
    changed = copy.deepcopy(proposal)
    changed["proposed_by"] = "scope-version-proposer"
    changed["proposal_reason"] = "Reduce one required scope with disclosure."
    changed["scope_items"][0]["priority"] = "OPTIONAL"
    changed["scope_items"][0]["inclusion_or_exclusion_reason"] = (
        "The researcher requests an optional result in the successor version."
    )
    changed["delivery_items"][0]["required_for_task_completion"] = False
    return changed


def _human_acceptance_strengthening(
    proposal: dict[str, object],
) -> dict[str, object]:
    changed = copy.deepcopy(proposal)
    changed["proposed_by"] = "scope-version-proposer"
    changed["proposal_reason"] = "Require explicit human acceptance."
    changed["delivery_items"][0]["human_acceptance_required"] = True
    changed["delivery_items"][0]["acceptance_criteria"].append(
        {
            "criterion_key": "researcher_accepts_delivery",
            "criterion_type": "RESEARCHER_CONFIRMATION",
            "target": "DELIVERY_ITEM_ACCEPTED",
            "operator": "EQ",
            "expected_value": True,
        }
    )
    return changed


def _with_recalculated_id(contract: dict[str, object]) -> dict[str, object]:
    changed = copy.deepcopy(contract)
    changed["delivery_scope_contract_id"] = _contract_id(changed)
    return changed


def _approve_bundle(
    root: Path,
    bundle,
    *,
    now: datetime,
):
    approval = DeliveryScopeApprovalWorkflow(root, now=lambda: now)
    prepared = approval.prepare(
        task_id=bundle.task_id,
        delivery_scope_contract_id=bundle.delivery_scope_contract_id,
    )
    approval.finalize_review(
        task_id=bundle.task_id,
        workflow_id=prepared["workflow_id"],
        scientific_review=_review(),
    )
    return approval.confirm_researcher_decision(
        task_id=bundle.task_id,
        workflow_id=prepared["workflow_id"],
        researcher_decision=_decision(),
    )


class DeliveryScopeContractVersionCompilerTests(unittest.TestCase):
    def test_reduction_binds_approved_parent_and_preserves_old_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, terminal = _approved_parent(
                root,
                "scope-version-reduction",
            )

            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )

            self.assertEqual(successor["delivery_scope_version"], 2)
            self.assertEqual(
                successor["parent_delivery_scope_contract_id"],
                parent.delivery_scope_contract_id,
            )
            self.assertEqual(
                successor["parent_delivery_scope_contract_artifact"],
                parent.contract_artifact,
            )
            self.assertEqual(
                successor["parent_delivery_scope_approval_id"],
                terminal["approval_id"],
            )
            self.assertEqual(successor["change_classification"], "SCOPE_REDUCTION")
            self.assertTrue(
                successor["fieldwise_change_summary"]["has_scope_reduction"]
            )
            self.assertFalse(successor["post_execution_scope_change"])
            self.assertEqual(parent.contract["status"], "PROPOSED")
            self.assertEqual(parent.contract["delivery_scope_version"], 1)

    def test_count_strengthening_is_not_scope_reduction(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-strengthening",
            )
            changed = copy.deepcopy(proposal)
            changed["proposed_by"] = "scope-version-proposer"
            changed["proposal_reason"] = "Require two admitted analysis results."
            changed["delivery_items"][0]["acceptance_criteria"][1][
                "expected_value"
            ] = 2

            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=changed,
            )

            self.assertEqual(
                successor["change_classification"],
                "SCOPE_EXPANSION_OR_CRITERIA_STRENGTHENING",
            )
            summary = successor["fieldwise_change_summary"]
            self.assertFalse(summary["has_scope_reduction"])
            self.assertTrue(summary["has_scope_expansion_or_strengthening"])
            self.assertFalse(successor["post_execution_scope_change"])

    def test_record_binding_count_strengthening_is_not_mixed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-binding-count",
            )
            changed = copy.deepcopy(proposal)
            changed["proposed_by"] = "scope-version-proposer"
            changed["proposal_reason"] = "Require two bound analysis records."
            changed["scope_items"][0]["expected_record_bindings"][0][
                "required_min_count"
            ] = 2
            changed["delivery_items"][0]["acceptance_criteria"][1][
                "expected_value"
            ] = 2

            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=changed,
            )

            self.assertEqual(
                successor["change_classification"],
                "SCOPE_EXPANSION_OR_CRITERIA_STRENGTHENING",
            )
            effects = {
                item["effect"]
                for item in successor["fieldwise_change_summary"]["changes"]
            }
            self.assertEqual(effects, {"STRENGTHENING"})

    def test_mixed_change_records_reduction_and_strengthening(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-mixed",
            )
            changed = _reduction(proposal)
            changed["delivery_items"][0]["required_artifact_types"].append(
                "analysis_source_data"
            )

            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=changed,
            )

            self.assertEqual(
                successor["change_classification"],
                "MIXED_SCOPE_CHANGE",
            )
            summary = successor["fieldwise_change_summary"]
            self.assertTrue(summary["has_scope_reduction"])
            self.assertTrue(summary["has_scope_expansion_or_strengthening"])

    def test_reduction_after_execution_is_runtime_derived_and_disclosed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, plan, proposal, _ = _approved_parent(
                root,
                "scope-version-post-execution",
            )
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )

            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )

            self.assertEqual(
                successor["contract_timing"],
                "RETROSPECTIVE_MIGRATION",
            )
            self.assertTrue(successor["post_execution_scope_change"])

    def test_strengthening_after_execution_is_not_labeled_reduction(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, plan, proposal, _ = _approved_parent(
                root,
                "scope-version-post-execution-strengthening",
            )
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )

            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_human_acceptance_strengthening(proposal),
            )

            self.assertEqual(successor["contract_timing"], "RETROSPECTIVE_MIGRATION")
            self.assertEqual(
                successor["change_classification"],
                "SCOPE_EXPANSION_OR_CRITERIA_STRENGTHENING",
            )
            self.assertFalse(successor["post_execution_scope_change"])

    def test_semantic_noop_and_unapproved_parent_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-noop",
            )
            unchanged = copy.deepcopy(proposal)
            unchanged["proposed_by"] = "another-proposer"
            unchanged["proposal_reason"] = "No semantic delivery change."
            with self.assertRaisesRegex(
                DeliveryScopeContractVersionError,
                "semantic no-op",
            ):
                DeliveryScopeContractVersionCompiler(
                    root,
                    now=lambda: base + timedelta(seconds=3),
                ).compile_change(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                    proposal=unchanged,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base = datetime.now(UTC)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-version-unapproved",
            )
            proposal = _proposal(graph, plan)
            contract = DeliveryScopeContractCompiler(
                root,
                now=lambda: base,
            ).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=proposal,
            )
            parent = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=1),
            ).persist(contract=contract)
            with self.assertRaisesRegex(
                DeliveryScopeContractVersionError,
                "lacks a valid approval terminal",
            ):
                DeliveryScopeContractVersionCompiler(
                    root,
                    now=lambda: base + timedelta(seconds=3),
                ).compile_change(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                    proposal=_reduction(proposal),
                )

    def test_successor_cannot_switch_root_plan_series(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, graph, plan, proposal, _ = _approved_parent(
                root,
                "scope-version-root-switch",
            )
            other = replace(plan, plan_id="plan_3333333333333333")
            ResearchPlanStore(root).persist(other)
            changed = _reduction(proposal)
            changed["root_plan_id"] = other.plan_id
            changed["root_plan_selection_reason"] = "Switch to the later root."

            with self.assertRaisesRegex(
                DeliveryScopeContractVersionError,
                "immutable source field",
            ):
                DeliveryScopeContractVersionCompiler(
                    root,
                    now=lambda: base + timedelta(seconds=3),
                ).compile_change(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                    proposal=changed,
                )

            self.assertEqual(graph.graph_id, parent.contract["graph_id"])

    def test_root_inventory_drift_is_neutral_and_cannot_mint_noop_version(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, plan, proposal, _ = _approved_parent(
                root,
                "scope-version-root-drift",
            )
            ResearchPlanStore(root).persist(
                replace(plan, plan_id="plan_4444444444444444")
            )
            reduction = _reduction(proposal)
            reduction["root_plan_selection_reason"] = (
                "Retain the root plan bound by the approved parent contract."
            )
            compiler = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            )

            successor = compiler.compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=reduction,
            )
            unchanged = copy.deepcopy(proposal)
            unchanged["proposed_by"] = "scope-version-proposer"
            unchanged["proposal_reason"] = "No scientific scope change."
            unchanged["root_plan_selection_reason"] = (
                "Retain the root plan bound by the approved parent contract."
            )

            self.assertEqual(successor["change_classification"], "SCOPE_REDUCTION")
            inventory_change = next(
                item
                for item in successor["fieldwise_change_summary"]["changes"]
                if item["path"] == "/non_selected_root_plan_ids"
            )
            self.assertEqual(inventory_change["effect"], "NEUTRAL")
            with self.assertRaisesRegex(
                DeliveryScopeContractVersionError,
                "semantic no-op",
            ):
                compiler.compile_change(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                    proposal=unchanged,
                )

    def test_successor_persists_loads_and_uses_same_six_stage_approval(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, parent_terminal = _approved_parent(
                root,
                "scope-version-persist-approve",
            )
            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )
            self.assertIsNone(
                DeliveryScopeContractStore(root).successor_for_parent(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                )
            )
            stored = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=4),
            ).persist(contract=successor)
            recovered = DeliveryScopeContractStore(root).successor_for_parent(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
            )
            self.assertIsNotNone(recovered)
            self.assertEqual(
                recovered.delivery_scope_contract_id,
                stored.delivery_scope_contract_id,
            )

            loaded = DeliveryScopeContractStore(root).load(
                task_id=stored.task_id,
                delivery_scope_contract_id=stored.delivery_scope_contract_id,
            )
            terminal = _approve_bundle(
                root,
                stored,
                now=base + timedelta(seconds=5),
            )

            self.assertEqual(loaded.contract, successor)
            self.assertEqual(terminal["status"], "DELIVERY_SCOPE_APPROVED")
            self.assertTrue(terminal["can_enter_e2o"])
            self.assertEqual(
                terminal["approval_manifest"]["delivery_scope_version"],
                2,
            )
            self.assertEqual(parent_terminal["status"], "DELIVERY_SCOPE_APPROVED")

    def test_approved_successor_can_be_parent_of_exact_next_version(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-chain",
            )
            second_contract = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )
            second = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=4),
            ).persist(contract=second_contract)
            _approve_bundle(
                root,
                second,
                now=base + timedelta(seconds=5),
            )
            third_proposal = _human_acceptance_strengthening(
                _reduction(proposal)
            )
            third_proposal["proposal_reason"] = (
                "Retain the reduced scope and strengthen human acceptance."
            )

            third_contract = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=6),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=second.delivery_scope_contract_id,
                proposal=third_proposal,
            )
            third = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=7),
            ).persist(contract=third_contract)

            self.assertEqual(third.contract["delivery_scope_version"], 3)
            self.assertEqual(
                third.contract["parent_delivery_scope_contract_id"],
                second.delivery_scope_contract_id,
            )
            self.assertEqual(
                third.contract["change_classification"],
                "SCOPE_EXPANSION_OR_CRITERIA_STRENGTHENING",
            )

    def test_store_rejects_parent_approval_summary_and_version_forgery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-forgery",
            )
            successor = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )
            cases = []

            parent_forgery = copy.deepcopy(successor)
            parent_forgery["parent_delivery_scope_contract_artifact"]["sha256"] = (
                "0" * 64
            )
            cases.append((parent_forgery, "parent Artifact changed"))

            approval_forgery = copy.deepcopy(successor)
            approval_forgery["parent_delivery_scope_approval_artifact"]["sha256"] = (
                "0" * 64
            )
            cases.append((approval_forgery, "exact approved parent"))

            summary_forgery = copy.deepcopy(successor)
            summary_forgery["fieldwise_change_summary"]["changes"][0][
                "before_sha256"
            ] = "0" * 64
            cases.append((summary_forgery, "change summary changed"))

            skipped_version = copy.deepcopy(successor)
            skipped_version["delivery_scope_version"] = 3
            skipped_version["fieldwise_change_summary"]["delivery_scope_version"] = 3
            cases.append((skipped_version, "parent version plus one"))

            classification_forgery = copy.deepcopy(successor)
            classification_forgery["change_classification"] = "NON_SCOPE_CHANGE"
            cases.append((classification_forgery, "classification changed"))

            disclosure_forgery = copy.deepcopy(successor)
            disclosure_forgery["post_execution_scope_change"] = True
            cases.append((disclosure_forgery, "disclosure changed"))

            for forged, message in cases:
                with self.subTest(message=message):
                    forged = _with_recalculated_id(forged)
                    with self.assertRaisesRegex(
                        DeliveryScopeContractStoreError,
                        message,
                    ):
                        DeliveryScopeContractStore(
                            root,
                            now=lambda: base + timedelta(seconds=4),
                        ).persist(contract=forged)

    def test_store_serializes_one_successor_per_parent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-one-child",
            )
            compiler = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            )
            reduction = compiler.compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )
            strengthening_proposal = _human_acceptance_strengthening(proposal)
            strengthening = compiler.compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=strengthening_proposal,
            )
            store = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=4),
            )
            first = store.persist(contract=reduction)

            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "already has another successor",
            ):
                store.persist(contract=strengthening)
            self.assertEqual(
                store.load(
                    task_id=parent.task_id,
                    delivery_scope_contract_id=first.delivery_scope_contract_id,
                ).contract,
                reduction,
            )

    def test_store_lock_allows_exactly_one_concurrent_successor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-concurrent-child",
            )
            compiler = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            )
            candidates = (
                compiler.compile_change(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                    proposal=_reduction(proposal),
                ),
                compiler.compile_change(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                    proposal=_human_acceptance_strengthening(proposal),
                ),
            )
            barrier = Barrier(2)

            def persist(candidate):
                barrier.wait()
                try:
                    bundle = DeliveryScopeContractStore(
                        root,
                        now=lambda: base + timedelta(seconds=4),
                    ).persist(contract=candidate)
                    return "PERSISTED", bundle.delivery_scope_contract_id
                except DeliveryScopeContractStoreError as error:
                    return "BLOCKED", str(error)

            with ThreadPoolExecutor(max_workers=2) as executor:
                results = tuple(executor.map(persist, candidates))

            self.assertEqual(
                sorted(result[0] for result in results),
                ["BLOCKED", "PERSISTED"],
            )
            self.assertIn(
                "already has another successor",
                next(result[1] for result in results if result[0] == "BLOCKED"),
            )

    def test_v1_parent_metadata_is_forbidden(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, _, _ = _approved_parent(
                root,
                "scope-version-v1-parent-fields",
            )
            forged = copy.deepcopy(parent.contract)
            forged["parent_delivery_scope_approval_id"] = (
                "delivery_scope_decision_0000000000000000"
            )
            forged = _with_recalculated_id(forged)

            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "schema validation",
            ):
                DeliveryScopeContractStore(
                    root,
                    now=lambda: base + timedelta(seconds=3),
                ).persist(contract=forged)

    def test_unapproved_v2_does_not_pass_approval_to_v3(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, parent, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-no-inherited-approval",
            )
            second_contract = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=3),
            ).compile_change(
                task_id=parent.task_id,
                parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
                proposal=_reduction(proposal),
            )
            second = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=4),
            ).persist(contract=second_contract)

            with self.assertRaisesRegex(
                DeliveryScopeContractVersionError,
                "lacks a valid approval terminal",
            ):
                DeliveryScopeContractVersionCompiler(
                    root,
                    now=lambda: base + timedelta(seconds=5),
                ).compile_change(
                    task_id=parent.task_id,
                    parent_delivery_scope_contract_id=(
                        second.delivery_scope_contract_id
                    ),
                    proposal=_human_acceptance_strengthening(
                        _reduction(proposal)
                    ),
                )

    def test_six_version_chain_remains_loadable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            base, current, _, _, proposal, _ = _approved_parent(
                root,
                "scope-version-depth-six",
            )
            current_proposal = _reduction(proposal)
            mutations = {
                3: lambda item: item["delivery_items"][0][
                    "acceptance_criteria"
                ].append(
                    {
                        "criterion_key": "researcher_accepts_delivery",
                        "criterion_type": "RESEARCHER_CONFIRMATION",
                        "target": "DELIVERY_ITEM_ACCEPTED",
                        "operator": "EQ",
                        "expected_value": True,
                    }
                ),
                4: lambda item: item["delivery_items"][0][
                    "acceptance_criteria"
                ][1].update({"expected_value": 2}),
                5: lambda item: item["delivery_items"][0][
                    "required_artifact_types"
                ].append("analysis_source_data"),
                6: lambda item: item["delivery_items"][0][
                    "required_validator_ids"
                ].append("analysis.secondary_review"),
            }
            for version in range(2, 7):
                if version == 3:
                    current_proposal["delivery_items"][0][
                        "human_acceptance_required"
                    ] = True
                mutation = mutations.get(version)
                if mutation is not None:
                    mutation(current_proposal)
                current_proposal["proposed_by"] = "scope-version-proposer"
                current_proposal["proposal_reason"] = (
                    f"Create deterministic delivery-scope version {version}."
                )
                offset = (version - 1) * 3
                contract = DeliveryScopeContractVersionCompiler(
                    root,
                    now=lambda offset=offset: base + timedelta(seconds=offset),
                ).compile_change(
                    task_id=current.task_id,
                    parent_delivery_scope_contract_id=(
                        current.delivery_scope_contract_id
                    ),
                    proposal=current_proposal,
                )
                current = DeliveryScopeContractStore(
                    root,
                    now=lambda offset=offset: base
                    + timedelta(seconds=offset + 1),
                ).persist(contract=contract)
                _approve_bundle(
                    root,
                    current,
                    now=base + timedelta(seconds=offset + 2),
                )

            loaded = DeliveryScopeContractStore(root).load(
                task_id=current.task_id,
                delivery_scope_contract_id=current.delivery_scope_contract_id,
            )
            self.assertEqual(loaded.contract["delivery_scope_version"], 6)
