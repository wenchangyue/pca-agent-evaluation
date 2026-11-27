from __future__ import annotations

import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pca_research_agent import mcp_server
from pca_research_agent.cli import main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.focus_store import FocusedPlanCompilationStore
from pca_research_agent.planning.scope_binding import (
    build_work_node_scope_binding,
    load_approved_delivery_scope,
)
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalWorkflow,
)
from pca_research_agent.task_completion.coverage import _resolve_plan_lineage
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
    DeliveryScopeContractError,
    _contract_id,
)
from pca_research_agent.task_completion.focused_delivery_scope import (
    FocusedDeliveryScopeAdapter,
    FocusedDeliveryScopeAdapterError,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)
from pca_research_agent.task_completion.versioning import (
    DeliveryScopeContractVersionCompiler,
)
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_focused_plan_compiler import _candidate_fixture


def _persist_focused(root: Path, task_id: str):
    compiler, candidate, receipt = _candidate_fixture(root, task_id=task_id)
    result = compiler.finalize(
        candidate=candidate,
        review_receipt=receipt,
        researcher_id="researcher-yue",
        decision_reason="Approve the explicitly limited execution.",
        reviewed_all_node_exclusions=True,
        reviewed_all_capability_class_gaps=True,
        reviewed_all_dependency_omissions=True,
        confirms_full_scope_claim_false=True,
        confirms_omitted_scope_remains_uncompleted=True,
        approved_experimental_capabilities=tuple(
            sorted(
                f"{item.capability_id}@{item.version}"
                for item in candidate.selections
                if item.maturity == "EXPERIMENTAL"
            )
        ),
    )
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return FocusedPlanCompilationStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    ).persist(result)


def _adapter(root: Path) -> FocusedDeliveryScopeAdapter:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return FocusedDeliveryScopeAdapter(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _contract_store(root: Path) -> DeliveryScopeContractStore:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return DeliveryScopeContractStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _approval_workflow(root: Path) -> DeliveryScopeApprovalWorkflow:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return DeliveryScopeApprovalWorkflow(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _version_compiler(root: Path) -> DeliveryScopeContractVersionCompiler:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return DeliveryScopeContractVersionCompiler(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _authoring(locked_scope_seed: list[dict[str, object]]) -> dict[str, object]:
    scope_items = []
    delivery_items = []
    for position, seed in enumerate(locked_scope_seed, start=1):
        node_id = str(seed["source_question_node_id"])
        covered = seed["coverage_state"] == "COVERED_BY_FOCUS"
        delivery_key = f"scope_delivery_{position}"
        record_type = "ANALYSIS_RESULT" if covered else "UNANSWERED"
        producer_type = (
            "WORK_NODE_COMPLETION" if covered else "CERTAINTY_WORKFLOW"
        )
        scope_items.append(
            {
                "question_node_id": node_id,
                "required_delivery_keys": [delivery_key],
                "expected_record_bindings": [
                    {
                        "claim_record_type": record_type,
                        "producer_type": producer_type,
                        "question_node_id": node_id,
                        "required_min_count": 1,
                        "join_fields": ["question_node_id"],
                    }
                ],
                "researcher_confirmation_required": False,
            }
        )
        delivery_items.append(
            {
                "delivery_key": delivery_key,
                "delivery_type": (
                    "ANALYSIS_RESULT_SET"
                    if covered
                    else "LIMITATIONS_AND_UNANSWERED_QUESTIONS"
                ),
                "description": (
                    "Exact focused analysis result."
                    if covered
                    else "Explicit record that this required question remains unanswered."
                ),
                "required_for_task_completion": True,
                "source_question_node_ids": [node_id],
                "required_artifact_types": [],
                "required_validator_ids": [],
                "acceptance_criteria": [
                    {
                        "criterion_key": f"one_record_{position}",
                        "criterion_type": "MINIMUM_COUNT",
                        "target": record_type,
                        "operator": "GTE",
                        "expected_value": 1,
                    }
                ],
                "human_acceptance_required": False,
            }
        )
    return {
        "schema_version": "1.0.0",
        "proposed_by": "delivery-scope-author",
        "proposal_reason": "Bind complete reviewed scope to one limited execution plan.",
        "scope_items": scope_items,
        "delivery_items": delivery_items,
    }


def _full_proposal(
    *,
    authoring: dict[str, object],
    locked_scope_seed: list[dict[str, object]],
    root_plan_id: str,
) -> dict[str, object]:
    seed_by_node = {
        str(item["source_question_node_id"]): item
        for item in locked_scope_seed
    }
    return {
        "schema_version": "1.0.0",
        "root_plan_id": root_plan_id,
        "root_plan_selection_reason": (
            "Selected by the exact researcher-approved focused compilation; "
            "ResearchTask delivery scope remains the complete reviewed source graph."
        ),
        "proposed_by": authoring["proposed_by"],
        "proposal_reason": authoring["proposal_reason"],
        "scope_items": [
            {
                **item,
                "priority": seed_by_node[str(item["question_node_id"])]["priority"],
                "disposition": seed_by_node[str(item["question_node_id"])][
                    "delivery_scope_disposition"
                ],
                "inclusion_or_exclusion_reason": seed_by_node[
                    str(item["question_node_id"])
                ]["delivery_scope_reason"],
            }
            for item in authoring["scope_items"]
        ],
        "delivery_items": copy.deepcopy(authoring["delivery_items"]),
    }


class FocusedDeliveryScopeAdapterTests(unittest.TestCase):
    def test_compiles_and_persists_full_scope_with_exact_focused_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-e2n-positive"
            focused = _persist_focused(root, task_id)
            adapter = _adapter(root)

            prepared = adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
            )
            seed = prepared["locked_scope_seed"]
            self.assertEqual(len(seed), len(focused.result.manifest.e2n_scope_seed))
            self.assertEqual(
                sum(item["coverage_state"] == "COVERED_BY_FOCUS" for item in seed),
                1,
            )
            self.assertEqual(
                sum(item["coverage_state"] == "UNCOVERED" for item in seed),
                len(seed) - 1,
            )
            scope_schema = prepared["model_request"]["json_schema"]["$defs"][
                "scopeAuthoring"
            ]
            self.assertNotIn("priority", scope_schema["properties"])
            self.assertNotIn("disposition", scope_schema["properties"])

            contract = adapter.compile_contract(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
                authoring=_authoring(seed),
            )
            self.assertEqual(
                contract["focused_plan_compilation_id"],
                focused.focused_plan_compilation_id,
            )
            self.assertEqual(
                contract["focused_plan_compilation_artifact"],
                focused.artifact_index_artifact,
            )
            self.assertEqual(contract["root_plan_id"], focused.result.plan.plan_id)
            self.assertEqual(
                contract["graph_id"],
                focused.result.manifest.source_graph_id,
            )
            self.assertEqual(
                contract["execution_graph_id"],
                focused.result.manifest.focused_graph_id,
            )
            self.assertNotEqual(contract["graph_id"], contract["execution_graph_id"])
            self.assertTrue(
                all(
                    item["priority"] == "REQUIRED"
                    and item["disposition"] == "INCLUDED"
                    for item in contract["scope_items"]
                )
            )
            stored = _contract_store(root).persist(contract=contract)
            loaded = _contract_store(root).load(
                task_id=task_id,
                delivery_scope_contract_id=stored.delivery_scope_contract_id,
            )
            self.assertEqual(loaded.contract, contract)

    def test_rejects_model_attempt_to_set_locked_scope_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-e2n-authoring-tamper"
            focused = _persist_focused(root, task_id)
            adapter = _adapter(root)
            prepared = adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
            )
            authoring = _authoring(prepared["locked_scope_seed"])
            authoring["scope_items"][0]["priority"] = "OPTIONAL"

            with self.assertRaises(FocusedDeliveryScopeAdapterError):
                adapter.compile_contract(
                    task_id=task_id,
                    focused_plan_compilation_id=(
                        focused.focused_plan_compilation_id
                    ),
                    authoring=authoring,
                )

    def test_rejects_analysis_result_claim_for_uncovered_question(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-e2n-false-coverage"
            focused = _persist_focused(root, task_id)
            adapter = _adapter(root)
            prepared = adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
            )
            authoring = _authoring(prepared["locked_scope_seed"])
            uncovered_position = next(
                position
                for position, item in enumerate(prepared["locked_scope_seed"])
                if item["coverage_state"] == "UNCOVERED"
            )
            binding = authoring["scope_items"][uncovered_position][
                "expected_record_bindings"
            ][0]
            binding["claim_record_type"] = "ANALYSIS_RESULT"
            binding["producer_type"] = "WORK_NODE_COMPLETION"
            authoring["delivery_items"][uncovered_position][
                "delivery_type"
            ] = "ANALYSIS_RESULT_SET"

            with self.assertRaisesRegex(
                FocusedDeliveryScopeAdapterError,
                "UNCOVERED focused scope",
            ):
                adapter.compile_contract(
                    task_id=task_id,
                    focused_plan_compilation_id=(
                        focused.focused_plan_compilation_id
                    ),
                    authoring=authoring,
                )

    def test_store_rejects_handcrafted_unanswered_producer_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-e2n-store-false-coverage"
            focused = _persist_focused(root, task_id)
            adapter = _adapter(root)
            prepared = adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
            )
            contract = adapter.compile_contract(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
                authoring=_authoring(prepared["locked_scope_seed"]),
            )
            tampered = copy.deepcopy(contract)
            unanswered_scope = next(
                item
                for item in tampered["scope_items"]
                if any(
                    binding["claim_record_type"] == "UNANSWERED"
                    for binding in item["expected_record_bindings"]
                )
            )
            unanswered_scope["expected_record_bindings"][0][
                "producer_type"
            ] = "WORK_NODE_COMPLETION"
            tampered["delivery_scope_contract_id"] = _contract_id(tampered)

            with self.assertRaisesRegex(
                DeliveryScopeContractStoreError,
                "incompatible record producer",
            ):
                _contract_store(root).persist(contract=tampered)

    def test_host_cli_and_mcp_expose_the_two_step_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-e2n-product"
            focused = _persist_focused(root, task_id)
            capability_registry, workflow_registry = synthetic_analysis_registries(root)
            bridge = CodexHostBridge(
                e2n_runs_root=root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )

            prepared = bridge.prepare_focused_delivery_scope(
                task_id,
                focused.focused_plan_compilation_id,
            )
            authoring = _authoring(prepared["locked_scope_seed"])

            output = StringIO()
            with patch(
                "pca_research_agent.cli.CodexHostBridge",
                return_value=bridge,
            ), redirect_stdout(output):
                self.assertEqual(
                    main(
                        [
                            "prepare-focused-delivery-scope",
                            "--task-id",
                            task_id,
                            "--focused-plan-compilation-id",
                            focused.focused_plan_compilation_id,
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
            cli_prepared = json.loads(output.getvalue())
            self.assertEqual(
                cli_prepared["focused_plan_compilation_id"],
                focused.focused_plan_compilation_id,
            )

            authoring_path = root / "focused_authoring.json"
            authoring_path.write_text(json.dumps(authoring), encoding="utf-8")
            output = StringIO()
            with patch(
                "pca_research_agent.cli.CodexHostBridge",
                return_value=bridge,
            ), redirect_stdout(output):
                self.assertEqual(
                    main(
                        [
                            "propose-focused-delivery-scope",
                            "--task-id",
                            task_id,
                            "--focused-plan-compilation-id",
                            focused.focused_plan_compilation_id,
                            "--authoring-file",
                            str(authoring_path),
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
            cli_persisted = json.loads(output.getvalue())
            self.assertEqual(
                cli_persisted["status"],
                "FOCUSED_DELIVERY_SCOPE_CONTRACT_PERSISTED",
            )

            with patch.object(mcp_server, "bridge", autospec=True) as mcp_bridge:
                mcp_bridge.prepare_focused_delivery_scope.return_value = prepared
                self.assertEqual(
                    mcp_server.prepare_focused_delivery_scope(
                        task_id,
                        focused.focused_plan_compilation_id,
                    ),
                    prepared,
                )
                mcp_bridge.prepare_focused_delivery_scope.assert_called_once_with(
                    task_id,
                    focused.focused_plan_compilation_id,
                )
                mcp_bridge.propose_focused_delivery_scope.return_value = cli_persisted
                self.assertEqual(
                    mcp_server.propose_focused_delivery_scope(
                        task_id,
                        focused.focused_plan_compilation_id,
                        authoring,
                    ),
                    cli_persisted,
                )
                mcp_bridge.propose_focused_delivery_scope.assert_called_once_with(
                    task_id,
                    focused.focused_plan_compilation_id,
                    authoring,
                )

    def test_approval_execution_binding_and_successor_keep_focused_provenance(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-e2n-lineage"
            focused = _persist_focused(root, task_id)
            adapter = _adapter(root)
            prepared = adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
            )
            authoring = _authoring(prepared["locked_scope_seed"])
            contract = adapter.compile_contract(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
                authoring=authoring,
            )
            parent = _contract_store(root).persist(contract=contract)
            workflow = _approval_workflow(root)
            approval = workflow.prepare(
                task_id=task_id,
                delivery_scope_contract_id=parent.delivery_scope_contract_id,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=approval["workflow_id"],
                scientific_review=_review(),
            )
            workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=approval["workflow_id"],
                researcher_decision=_decision(),
            )

            capability_registry, workflow_registry = synthetic_analysis_registries(root)
            approved = load_approved_delivery_scope(
                root,
                task_id=task_id,
                delivery_scope_contract_id=parent.delivery_scope_contract_id,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            binding = build_work_node_scope_binding(
                approved,
                plan=focused.result.plan,
                node=focused.result.plan.nodes[0],
            )
            self.assertEqual(
                binding["delivery_scope_contract_id"],
                parent.delivery_scope_contract_id,
            )
            lineage = _resolve_plan_lineage(
                plans=ResearchPlanStore(root).plans(task_id=task_id),
                approved=approved,
            )
            self.assertEqual(
                tuple(plan.plan_id for plan in lineage),
                (focused.result.plan.plan_id,),
            )

            successor_proposal = _full_proposal(
                authoring=authoring,
                locked_scope_seed=prepared["locked_scope_seed"],
                root_plan_id=focused.result.plan.plan_id,
            )
            successor_proposal["proposed_by"] = "scope-successor-author"
            successor_proposal["proposal_reason"] = (
                "Strengthen one delivery with an additional independent validator."
            )
            successor_proposal["delivery_items"][0][
                "required_validator_ids"
            ].append("analysis.additional_independent_review")
            successor = _version_compiler(root).compile_change(
                task_id=task_id,
                parent_delivery_scope_contract_id=(
                    parent.delivery_scope_contract_id
                ),
                proposal=successor_proposal,
            )
            self.assertEqual(successor["delivery_scope_version"], 2)
            for field in (
                "focused_plan_compilation_id",
                "focused_plan_compilation_artifact",
                "execution_graph_id",
                "execution_review_id",
            ):
                self.assertEqual(successor[field], parent.contract[field])
            persisted_successor = _contract_store(root).persist(
                contract=successor
            )
            self.assertEqual(
                persisted_successor.contract["parent_delivery_scope_contract_id"],
                parent.delivery_scope_contract_id,
            )

    def test_compiler_rejects_direct_locked_seed_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-e2n-compiler-tamper"
            focused = _persist_focused(root, task_id)
            adapter = _adapter(root)
            prepared = adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
            )
            authoring = _authoring(prepared["locked_scope_seed"])
            contract = adapter.compile_contract(
                task_id=task_id,
                focused_plan_compilation_id=(
                    focused.focused_plan_compilation_id
                ),
                authoring=authoring,
            )
            proposal = {
                "schema_version": "1.0.0",
                "root_plan_id": contract["root_plan_id"],
                "root_plan_selection_reason": contract[
                    "root_plan_selection_reason"
                ],
                "proposed_by": authoring["proposed_by"],
                "proposal_reason": authoring["proposal_reason"],
                "scope_items": copy.deepcopy(authoring["scope_items"]),
                "delivery_items": copy.deepcopy(authoring["delivery_items"]),
            }
            for item, seed in zip(
                proposal["scope_items"],
                prepared["locked_scope_seed"],
                strict=True,
            ):
                item.update(
                    {
                        "priority": seed["priority"],
                        "disposition": seed["delivery_scope_disposition"],
                        "inclusion_or_exclusion_reason": seed[
                            "delivery_scope_reason"
                        ],
                    }
                )
            proposal["scope_items"][0]["priority"] = "OPTIONAL"

            with self.assertRaises(DeliveryScopeContractError):
                DeliveryScopeContractCompiler(root).compile_initial(
                    task_id=task_id,
                    decomposition_bundle_id=(
                        focused.result.manifest.source_decomposition_bundle_id
                    ),
                    proposal=proposal,
                    focused_plan_compilation_id=(
                        focused.focused_plan_compilation_id
                    ),
                )
