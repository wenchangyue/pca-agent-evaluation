from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jsonschema

from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.planning.builder import (
    CapabilitySelection,
    ResearchPlanBuilder,
)
from pca_research_agent.planning.executor import (
    AnalysisPlanExecutionError,
    AnalysisPlanExecutor,
)
from pca_research_agent.planning.models import (
    PlanEdge,
    ReplanTrigger,
    derive_revision_plan_id,
)
from pca_research_agent.planning.replanner import (
    ReplanRequest,
    ResearchPlanReplanError,
    ResearchPlanReplanner,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.scope_binding import (
    load_approved_delivery_scope,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalWorkflow,
)
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
)
from pca_research_agent.task_completion.store import DeliveryScopeContractStore
from pca_research_agent.task_completion.versioning import (
    DeliveryScopeContractVersionCompiler,
)
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_delivery_scope_contract import (
    _proposal,
    _two_node_sources,
)
from tests.unit.test_delivery_scope_versioning import (
    _approve_bundle,
    _approved_parent,
    _reduction,
)
from tests.unit.test_plan_execution_runtime import (
    _FakeRegistry,
    _finalize,
    _WorkflowFactory,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _complete_source(
    root: Path,
    *,
    task_id: str,
    bind_contract: bool,
):
    base, contract, _, plan, proposal, _ = _approved_parent(root, task_id)
    capability_id = plan.nodes[0].capability_id
    executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
        _FakeRegistry({capability_id: _WorkflowFactory(capability_id, [None])}),
        capability_registry=synthetic_analysis_registries(root)[0],
    )
    stage = executor.execute(
        runs_root=root,
        task_id=task_id,
        plan_id=plan.plan_id,
        work_node_id=plan.nodes[0].work_node_id,
        delivery_scope_contract_id=(contract.delivery_scope_contract_id if bind_contract else None),
    )
    _finalize(
        root=root,
        task_id=task_id,
        analysis_id=str(stage["analysis_id"]),
    )
    executor.reconcile_analysis_review(
        runs_root=root,
        task_id=task_id,
        analysis_id=str(stage["analysis_id"]),
    )
    return contract, plan, proposal, base


def _fresh_candidate(plan):
    return replace(
        plan,
        schema_version="1.0.0",
        plan_version=1,
        plan_series_id=None,
        parent_plan_id=None,
        parent_plan_version=None,
        replan_trigger=None,
        replan_reason=None,
        replanned_by=None,
        source_work_node_id=None,
        source_last_event_id=None,
        change_summary=None,
        delivery_scope_contract_id=None,
        delivery_scope_version=None,
        delivery_scope_contract_artifact=None,
        delivery_scope_approval_id=None,
        delivery_scope_approval_artifact=None,
        inherited_completion_records=(),
        global_stop_conditions=(
            *plan.global_stop_conditions,
            "Stop if the delivery scope cannot be revalidated.",
        ),
    )


def _revise(root: Path, contract_id: str, plan, *, candidate=None):
    candidate = candidate or _fresh_candidate(plan)
    return ResearchPlanReplanner(root).revise(
        request=ReplanRequest(
            task_id=plan.task_id,
            source_plan_id=plan.plan_id,
            trigger=ReplanTrigger.USER_CHANGE,
            reason="Add a fail-closed delivery-scope stop condition.",
            requested_by="test-researcher",
            delivery_scope_contract_id=contract_id,
        ),
        candidate_plan=candidate,
    )


def _approved_two_node_parent(root: Path, task_id: str):
    base = datetime.now(UTC)
    intent, graph, review = _two_node_sources()
    decomposition = TaskDecompositionBundleStore(root).persist(
        task_id=task_id,
        intent=intent,
        question_graph=graph,
        scientific_review=review,
        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
    )
    selections = tuple(
        CapabilitySelection(
            node_id=node.node_id,
            capability_id="pca.survival.tp53_pfs",
            version="0.1.0",
        )
        for node in graph.nodes
    )
    capability_registry, _ = synthetic_analysis_registries(root)
    plan = ResearchPlanBuilder(capability_registry).build(
        task_id=task_id,
        graph=graph,
        review=review,
        selections=selections,
        experimental_approvals=("pca.survival.tp53_pfs@0.1.0",),
    )
    upstream, downstream = plan.nodes
    downstream = replace(
        downstream,
        dependencies=(upstream.work_node_id,),
    )
    plan = replace(
        plan,
        nodes=(upstream, downstream),
        edges=(
            PlanEdge(
                source=upstream.work_node_id,
                target=downstream.work_node_id,
            ),
        ),
    )
    ResearchPlanStore(root).persist(plan)

    proposal = _proposal(graph, plan)
    second_scope = copy.deepcopy(proposal["scope_items"][0])
    second_scope["question_node_id"] = graph.nodes[1].node_id
    second_scope["required_delivery_keys"] = ["replication_result"]
    second_scope["expected_record_bindings"][0]["question_node_id"] = graph.nodes[1].node_id
    second_delivery = copy.deepcopy(proposal["delivery_items"][0])
    second_delivery["delivery_key"] = "replication_result"
    second_delivery["description"] = "Reviewed replication result."
    second_delivery["source_question_node_ids"] = [graph.nodes[1].node_id]
    proposal["scope_items"].append(second_scope)
    proposal["delivery_items"].append(second_delivery)

    contract = DeliveryScopeContractCompiler(
        root,
        now=lambda: base,
    ).compile_initial(
        task_id=task_id,
        decomposition_bundle_id=decomposition.decomposition_bundle_id,
        proposal=proposal,
    )
    stored = DeliveryScopeContractStore(
        root,
        now=lambda: base + timedelta(seconds=1),
    ).persist(contract=contract)
    approval = DeliveryScopeApprovalWorkflow(
        root,
        now=lambda: base + timedelta(seconds=2),
    )
    prepared = approval.prepare(
        task_id=task_id,
        delivery_scope_contract_id=stored.delivery_scope_contract_id,
    )
    approval.finalize_review(
        task_id=task_id,
        workflow_id=prepared["workflow_id"],
        scientific_review=_review(),
    )
    approval.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=prepared["workflow_id"],
        researcher_decision=_decision(),
    )
    return stored, plan, proposal, base


def _complete_all_nodes(root: Path, contract, plan) -> None:
    capability_id = plan.nodes[0].capability_id
    executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
        _FakeRegistry({capability_id: _WorkflowFactory(capability_id, [None, None])}),
        capability_registry=synthetic_analysis_registries(root)[0],
    )
    for node in plan.nodes:
        stage = executor.execute(
            runs_root=root,
            task_id=plan.task_id,
            plan_id=plan.plan_id,
            work_node_id=node.work_node_id,
            delivery_scope_contract_id=contract.delivery_scope_contract_id,
        )
        _finalize(
            root=root,
            task_id=plan.task_id,
            analysis_id=str(stage["analysis_id"]),
        )
        executor.reconcile_analysis_review(
            runs_root=root,
            task_id=plan.task_id,
            analysis_id=str(stage["analysis_id"]),
        )


def _approved_reduction(root: Path, parent, proposal, base):
    successor_contract = DeliveryScopeContractVersionCompiler(
        root,
        now=lambda: base + timedelta(seconds=10),
    ).compile_change(
        task_id=parent.task_id,
        parent_delivery_scope_contract_id=parent.delivery_scope_contract_id,
        proposal=_reduction(proposal),
    )
    successor = DeliveryScopeContractStore(
        root,
        now=lambda: base + timedelta(seconds=11),
    ).persist(contract=successor_contract)
    _approve_bundle(
        root,
        successor,
        now=base + timedelta(seconds=12),
    )
    return successor


class PlanCompletionInheritanceTests(unittest.TestCase):
    def test_exact_scope_bound_completion_is_inherited_without_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-exact",
                bind_contract=True,
            )

            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            state = PlanExecutionStore(root).state(
                task_id=source.task_id,
                plan_id=revised.plan_id,
            )

            self.assertEqual(revised.schema_version, "3.0.0")
            self.assertEqual(len(revised.inherited_completion_records), 1)
            self.assertEqual(state.event_count, 0)
            self.assertEqual(
                state.node(source.nodes[0].work_node_id).status,
                WorkNodeRuntimeStatus.COMPLETED,
            )
            self.assertEqual(
                state.node(source.nodes[0].work_node_id).attempt_count,
                0,
            )
            with self.assertRaisesRegex(
                AnalysisPlanExecutionError,
                "COMPLETED",
            ):
                AnalysisPlanExecutor(
                    _FakeRegistry(  # type: ignore[arg-type]
                        {
                            source.nodes[0].capability_id: _WorkflowFactory(
                                source.nodes[0].capability_id,
                                [None],
                            )
                        }
                    ),
                    capability_registry=synthetic_analysis_registries(root)[0],
                ).execute(
                    runs_root=root,
                    task_id=source.task_id,
                    plan_id=revised.plan_id,
                    work_node_id=source.nodes[0].work_node_id,
                )

            schema = json.loads(
                (PROJECT_ROOT / "schemas" / "research_plan_graph_v3.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            jsonschema.Draft202012Validator.check_schema(schema)
            jsonschema.Draft202012Validator(schema).validate(revised.to_dict())

    def test_legacy_completion_is_not_inherited(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-legacy",
                bind_contract=False,
            )

            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            state = PlanExecutionStore(root).state(
                task_id=source.task_id,
                plan_id=revised.plan_id,
            )

            self.assertEqual(revised.inherited_completion_records, ())
            self.assertEqual(
                state.node(source.nodes[0].work_node_id).status,
                WorkNodeRuntimeStatus.READY,
            )

    def test_changed_scope_forces_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            parent, source, proposal, base = _complete_source(
                root,
                task_id="plan-inherit-scope-change",
                bind_contract=True,
            )
            successor = _approved_reduction(
                root,
                parent,
                proposal,
                base,
            )

            revised = _revise(
                root,
                successor.delivery_scope_contract_id,
                source,
            )
            state = PlanExecutionStore(root).state(
                task_id=source.task_id,
                plan_id=revised.plan_id,
            )

            self.assertEqual(revised.inherited_completion_records, ())
            self.assertEqual(
                state.node(source.nodes[0].work_node_id).status,
                WorkNodeRuntimeStatus.READY,
            )

    def test_inherited_record_tampering_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-tamper",
                bind_contract=True,
            )
            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            plan_path = (
                root / source.task_id / "plans" / revised.plan_id / "research_plan_graph.json"
            )
            index_path = plan_path.with_name("artifact_index.json")
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
            payload["inherited_completion_records"][0]["current_work_node_sha256"] = "0" * 64
            content = (
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
            plan_path.write_bytes(content)
            index = json.loads(index_path.read_text(encoding="utf-8"))
            index["files"][0]["sha256"] = hashlib.sha256(content).hexdigest()
            index["files"][0]["byte_size"] = len(content)
            index_path.write_text(
                json.dumps(
                    index,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                PlanExecutionError,
                "immutable plan_id",
            ):
                PlanExecutionStore(root).state(
                    task_id=source.task_id,
                    plan_id=revised.plan_id,
                )

    def test_ancestor_review_event_truncation_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-event-truncation",
                bind_contract=True,
            )
            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            event_log = (
                root
                / source.task_id
                / "plans"
                / source.plan_id
                / "execution"
                / "events.jsonl"
            )
            lines = event_log.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(lines), 3)
            event_log.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(
                PlanExecutionError,
                "ancestor's current approval",
            ):
                PlanExecutionStore(root).state(
                    task_id=source.task_id,
                    plan_id=revised.plan_id,
                )

    def test_contract_bound_plan_cannot_downgrade_to_v2(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-no-downgrade",
                bind_contract=True,
            )
            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )

            with self.assertRaisesRegex(
                ResearchPlanReplanError,
                "cannot be revised without",
            ):
                ResearchPlanReplanner(root).revise(
                    request=ReplanRequest(
                        task_id=source.task_id,
                        source_plan_id=revised.plan_id,
                        trigger=ReplanTrigger.NEW_EVIDENCE,
                        reason="Attempt an unbound revision.",
                        requested_by="test-researcher",
                    ),
                    candidate_plan=_fresh_candidate(revised),
                )

    def test_contract_bound_plan_cannot_roll_back_scope_version(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            parent, source, proposal, base = _complete_source(
                root,
                task_id="plan-inherit-no-contract-rollback",
                bind_contract=True,
            )
            successor = _approved_reduction(
                root,
                parent,
                proposal,
                base,
            )
            revised = _revise(
                root,
                successor.delivery_scope_contract_id,
                source,
            )

            with self.assertRaisesRegex(
                PlanExecutionError,
                "Execution contract differs",
            ):
                PlanExecutionStore(root).start_attempt(
                    plan=revised,
                    work_node_id=source.nodes[0].work_node_id,
                    delivery_scope_contract_id=(
                        parent.delivery_scope_contract_id
                    ),
                )

            with self.assertRaisesRegex(
                ResearchPlanReplanError,
                "rollback",
            ):
                _revise(
                    root,
                    parent.delivery_scope_contract_id,
                    revised,
                )

    def test_candidate_edges_must_equal_work_node_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-edge-mismatch",
                bind_contract=True,
            )
            node = source.nodes[0]
            candidate = replace(
                _fresh_candidate(source),
                edges=(
                    PlanEdge(
                        source=node.work_node_id,
                        target=node.work_node_id,
                    ),
                ),
            )

            with self.assertRaisesRegex(
                ResearchPlanReplanError,
                "edges differ",
            ):
                _revise(
                    root,
                    contract.delivery_scope_contract_id,
                    source,
                    candidate=candidate,
                )

    def test_public_store_rejects_forged_v3_inheritance_before_write(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-store-gate",
                bind_contract=True,
            )
            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            shutil.rmtree(
                root / source.task_id / "plans" / revised.plan_id
            )
            record = replace(
                revised.inherited_completion_records[0],
                current_work_node_sha256="0" * 64,
            )
            forged = replace(
                revised,
                plan_id="plan_0000000000000000",
                inherited_completion_records=(record,),
            )
            forged = replace(
                forged,
                plan_id=derive_revision_plan_id(forged),
            )

            with self.assertRaisesRegex(
                ResearchPlanStoreError,
                "deterministically derived|digest changed",
            ):
                ResearchPlanStore(root).persist(forged)
            self.assertFalse(
                (
                    root
                    / source.task_id
                    / "plans"
                    / forged.plan_id
                ).exists()
            )

    def test_v2_plan_events_cannot_mix_delivery_scope_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            parent, source, proposal, base = _approved_two_node_parent(
                root,
                "plan-inherit-no-mixed-contracts",
            )
            capability_id = source.nodes[0].capability_id
            executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
                _FakeRegistry(
                    {
                        capability_id: _WorkflowFactory(
                            capability_id,
                            [None, None],
                        )
                    }
                ),
                capability_registry=synthetic_analysis_registries(root)[0],
            )
            stage = executor.execute(
                runs_root=root,
                task_id=source.task_id,
                plan_id=source.plan_id,
                work_node_id=source.nodes[0].work_node_id,
                delivery_scope_contract_id=parent.delivery_scope_contract_id,
            )
            _finalize(
                root=root,
                task_id=source.task_id,
                analysis_id=str(stage["analysis_id"]),
            )
            executor.reconcile_analysis_review(
                runs_root=root,
                task_id=source.task_id,
                analysis_id=str(stage["analysis_id"]),
            )
            changed = copy.deepcopy(proposal)
            changed["proposed_by"] = "scope-version-proposer"
            changed["proposal_reason"] = "Strengthen replication acceptance."
            changed["delivery_items"][1]["acceptance_criteria"][1][
                "expected_value"
            ] = 2
            successor_contract = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=10),
            ).compile_change(
                task_id=source.task_id,
                parent_delivery_scope_contract_id=(
                    parent.delivery_scope_contract_id
                ),
                proposal=changed,
            )
            successor = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=11),
            ).persist(contract=successor_contract)
            _approve_bundle(
                root,
                successor,
                now=base + timedelta(seconds=12),
            )

            with self.assertRaisesRegex(
                AnalysisPlanExecutionError,
                "different delivery-scope contracts",
            ):
                executor.execute(
                    runs_root=root,
                    task_id=source.task_id,
                    plan_id=source.plan_id,
                    work_node_id=source.nodes[1].work_node_id,
                    delivery_scope_contract_id=(
                        successor.delivery_scope_contract_id
                    ),
                )

    def test_removed_then_readded_work_node_does_not_inherit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-remove-readd",
                bind_contract=True,
            )
            retained = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            removed_candidate = replace(
                _fresh_candidate(retained),
                nodes=(),
                edges=(),
                coverage_budget=replace(
                    retained.coverage_budget,
                    question_node_count=0,
                    covered_question_node_count=0,
                    requested_capability_class_count=0,
                    covered_capability_class_count=0,
                ),
            )
            removed = _revise(
                root,
                contract.delivery_scope_contract_id,
                retained,
                candidate=removed_candidate,
            )
            readded_candidate = replace(
                _fresh_candidate(removed),
                nodes=source.nodes,
                edges=source.edges,
                coverage_budget=source.coverage_budget,
            )
            readded = _revise(
                root,
                contract.delivery_scope_contract_id,
                removed,
                candidate=readded_candidate,
            )
            state = PlanExecutionStore(root).state(
                task_id=source.task_id,
                plan_id=readded.plan_id,
            )

            self.assertEqual(readded.inherited_completion_records, ())
            self.assertEqual(
                state.node(source.nodes[0].work_node_id).status,
                WorkNodeRuntimeStatus.READY,
            )

    def test_nested_contract_and_plan_verification_is_thread_safe(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-lock-order",
                bind_contract=True,
            )
            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )

            with ThreadPoolExecutor(max_workers=2) as pool:
                state_future = pool.submit(
                    PlanExecutionStore(root).state,
                    task_id=source.task_id,
                    plan_id=revised.plan_id,
                )
                contract_future = pool.submit(
                    load_approved_delivery_scope,
                    root,
                    task_id=source.task_id,
                    delivery_scope_contract_id=(
                        contract.delivery_scope_contract_id
                    ),
                )
                state = state_future.result(timeout=15)
                approved = contract_future.result(timeout=15)

            self.assertEqual(state.status.value, "COMPLETED")
            self.assertEqual(
                approved.bundle.delivery_scope_contract_id,
                contract.delivery_scope_contract_id,
            )

    def test_unapproved_successor_contract_cannot_create_v3_plan(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            parent, source, proposal, base = _complete_source(
                root,
                task_id="plan-inherit-unapproved",
                bind_contract=True,
            )
            successor_contract = DeliveryScopeContractVersionCompiler(
                root,
                now=lambda: base + timedelta(seconds=10),
            ).compile_change(
                task_id=source.task_id,
                parent_delivery_scope_contract_id=(parent.delivery_scope_contract_id),
                proposal=_reduction(proposal),
            )
            successor = DeliveryScopeContractStore(
                root,
                now=lambda: base + timedelta(seconds=11),
            ).persist(contract=successor_contract)

            with self.assertRaisesRegex(
                ResearchPlanReplanError,
                "valid positive approval",
            ):
                _revise(
                    root,
                    successor.delivery_scope_contract_id,
                    source,
                )

    def test_inheritance_propagates_to_later_plan_version(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-chain",
                bind_contract=True,
            )
            first = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            second = _revise(
                root,
                contract.delivery_scope_contract_id,
                first,
            )

            first_record = first.inherited_completion_records[0]
            second_record = second.inherited_completion_records[0]
            state = PlanExecutionStore(root).state(
                task_id=source.task_id,
                plan_id=second.plan_id,
            )
            self.assertEqual(second.plan_version, 3)
            self.assertEqual(
                second_record.ancestor_plan_id,
                first_record.ancestor_plan_id,
            )
            self.assertEqual(
                state.node(source.nodes[0].work_node_id).status,
                WorkNodeRuntimeStatus.COMPLETED,
            )

    def test_v3_contract_metadata_does_not_make_a_noop_revision_substantive(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _complete_source(
                root,
                task_id="plan-inherit-noop",
                bind_contract=True,
            )
            first = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            candidate = replace(
                _fresh_candidate(first),
                global_stop_conditions=first.global_stop_conditions,
            )

            with self.assertRaisesRegex(
                ResearchPlanReplanError,
                "substantive change",
            ):
                _revise(
                    root,
                    contract.delivery_scope_contract_id,
                    first,
                    candidate=candidate,
                )

    def test_completed_dependent_is_not_inherited_when_upstream_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _approved_two_node_parent(
                root,
                "plan-inherit-dependency",
            )
            _complete_all_nodes(root, contract, source)
            upstream, downstream = source.nodes
            candidate = _fresh_candidate(source)
            candidate = replace(
                candidate,
                nodes=(
                    replace(
                        upstream,
                        question=f"{upstream.question} Re-evaluate the model.",
                    ),
                    downstream,
                ),
            )

            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
                candidate=candidate,
            )
            state = PlanExecutionStore(root).state(
                task_id=source.task_id,
                plan_id=revised.plan_id,
            )

            self.assertEqual(revised.inherited_completion_records, ())
            self.assertEqual(
                state.node(upstream.work_node_id).status,
                WorkNodeRuntimeStatus.READY,
            )
            self.assertEqual(
                state.node(downstream.work_node_id).status,
                WorkNodeRuntimeStatus.WAITING_DEPENDENCIES,
            )

    def test_inherited_upstream_releases_new_plan_downstream_execution(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, source, _, _ = _approved_two_node_parent(
                root,
                "plan-inherit-release",
            )
            capability_id = source.nodes[0].capability_id
            executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
                _FakeRegistry(
                    {
                        capability_id: _WorkflowFactory(
                            capability_id,
                            [None, None],
                        )
                    }
                ),
                capability_registry=synthetic_analysis_registries(root)[0],
            )
            upstream_stage = executor.execute(
                runs_root=root,
                task_id=source.task_id,
                plan_id=source.plan_id,
                work_node_id=source.nodes[0].work_node_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            _finalize(
                root=root,
                task_id=source.task_id,
                analysis_id=str(upstream_stage["analysis_id"]),
            )
            executor.reconcile_analysis_review(
                runs_root=root,
                task_id=source.task_id,
                analysis_id=str(upstream_stage["analysis_id"]),
            )

            revised = _revise(
                root,
                contract.delivery_scope_contract_id,
                source,
            )
            before = executor.state(
                runs_root=root,
                task_id=source.task_id,
                plan_id=revised.plan_id,
            )
            self.assertEqual(len(revised.inherited_completion_records), 1)
            self.assertEqual(
                before.node(source.nodes[1].work_node_id).status,
                WorkNodeRuntimeStatus.READY,
            )

            downstream_stage = executor.execute(
                runs_root=root,
                task_id=source.task_id,
                plan_id=revised.plan_id,
                work_node_id=source.nodes[1].work_node_id,
            )
            _finalize(
                root=root,
                task_id=source.task_id,
                analysis_id=str(downstream_stage["analysis_id"]),
            )
            executor.reconcile_analysis_review(
                runs_root=root,
                task_id=source.task_id,
                analysis_id=str(downstream_stage["analysis_id"]),
            )
            after = executor.state(
                runs_root=root,
                task_id=source.task_id,
                plan_id=revised.plan_id,
            )
            self.assertEqual(after.status.value, "COMPLETED")


if __name__ == "__main__":
    unittest.main()
