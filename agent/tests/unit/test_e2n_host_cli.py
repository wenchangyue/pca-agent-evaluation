from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pca_research_agent.cli import main
from pca_research_agent.host_bridge import CodexHostBridge, E2nHostBridgeError
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIProviderConfigurationError,
)
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.task_completion.approval import DeliveryScopeApprovalStore
from pca_research_agent.task_completion.store import DeliveryScopeContractStore
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_delivery_scope_contract import (
    _persist_sources_and_plan,
    _proposal,
)
from tests.unit.test_delivery_scope_versioning import (
    _human_acceptance_strengthening,
    _reduction,
)


def _approved_review_payload(nodes: list[dict[str, object]]) -> dict[str, object]:
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} is adequate for the approved graph.",
                "affected_node_ids": [],
            }
            for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
        ],
        "node_reviews": [
            {
                "node_id": node["node_id"],
                "verdict": "KEEP",
                "rationale": "The node is required and scientifically bounded.",
                "revised_question": None,
            }
            for node in nodes
        ],
        "missing_questions": [],
        "clarification_questions": [],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": "The exact graph may proceed to capability retrieval.",
    }


class E2nHostBridgeTests(unittest.TestCase):
    def test_openai_scientific_review_host_returns_exact_receipt_and_review(self) -> None:
        text = "请系统研究 NEPC 的定义与分层。"
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__definition_context",
                "question": "当前任务中如何定义并分层 NEPC？",
                "why_included": "定义疾病实体是后续研究的前提。",
                "selection_reason": "该节点直接限定研究对象。",
            }
        ]

        class _Provider:
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs
                self.last_receipt = SimpleNamespace(
                    to_dict=lambda: {
                        "call_id": "provider_call_host_review",
                        "operation": "scientific_review",
                        "status": "SUCCESS",
                    }
                )

            def review_question_graph(
                self,
                payload: dict[str, object],
            ) -> dict[str, object]:
                graph = payload["research_question_graph"]
                return _approved_review_payload(graph["nodes"])  # type: ignore[index]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bridge = CodexHostBridge(e2n_runs_root=root)
            intent = bridge.prepare_intent(text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIScientificReviewClient",
                _Provider,
            ):
                result = bridge.run_openai_scientific_review(
                    text,
                    "host-review-task",
                    intent,
                    selected_nodes,
                )

        self.assertEqual(result["status"], "SCIENTIFIC_REVIEW_COMPLETED")
        self.assertEqual(result["scientific_review"]["status"], "APPROVED")
        self.assertEqual(
            result["provider_call"]["call_id"],
            "provider_call_host_review",
        )

    def test_openai_scientific_review_host_preserves_receipt_when_locally_rejected(
        self,
    ) -> None:
        text = "请系统研究 NEPC 的定义与分层。"
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__definition_context",
                "question": "当前任务中如何定义并分层 NEPC？",
                "why_included": "定义疾病实体是后续研究的前提。",
                "selection_reason": "该节点直接限定研究对象。",
            }
        ]

        class _RejectedProvider:
            def __init__(self, **kwargs: object) -> None:
                del kwargs
                self.last_receipt = SimpleNamespace(
                    to_dict=lambda: {
                        "call_id": "provider_call_rejected_review",
                        "operation": "scientific_review",
                        "status": "SUCCESS",
                    }
                )

            def review_question_graph(
                self,
                payload: dict[str, object],
            ) -> dict[str, object]:
                graph = payload["research_question_graph"]
                review = _approved_review_payload(graph["nodes"])  # type: ignore[index]
                review["dimension_results"][0]["dimension"] = (  # type: ignore[index]
                    review["dimension_results"][1]["dimension"]  # type: ignore[index]
                )
                return review

        with tempfile.TemporaryDirectory() as directory:
            bridge = CodexHostBridge(e2n_runs_root=Path(directory))
            intent = bridge.prepare_intent(text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIScientificReviewClient",
                _RejectedProvider,
            ):
                result = bridge.run_openai_scientific_review(
                    text,
                    "host-rejected-review-task",
                    intent,
                    selected_nodes,
                )

        self.assertEqual(result["status"], "SCIENTIFIC_REVIEW_REJECTED")
        self.assertEqual(
            result["provider_call"]["call_id"],
            "provider_call_rejected_review",
        )
        self.assertNotIn("scientific_review", result)
        self.assertIn("Duplicate review dimension", result["error"])

    def test_openai_scientific_review_host_returns_failed_provider_receipt(self) -> None:
        text = "请系统研究 NEPC 的定义与分层。"
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__definition_context",
                "question": "当前任务中如何定义并分层 NEPC？",
                "why_included": "定义疾病实体是后续研究的前提。",
                "selection_reason": "该节点直接限定研究对象。",
            }
        ]

        class _FailedProvider:
            def __init__(self, **kwargs: object) -> None:
                del kwargs
                self.last_receipt = SimpleNamespace(
                    to_dict=lambda: {
                        "call_id": "provider_call_failed_review",
                        "operation": "scientific_review",
                        "status": "FAILED",
                    }
                )

            def review_question_graph(self, payload: object) -> dict[str, object]:
                del payload
                raise OpenAIProviderCallError(
                    "OpenAI ScientificReview call failed: RuntimeError",
                    call_id="provider_call_failed_review",
                    receipt_path=(
                        "host-failed-review/provider_calls/"
                        "provider_call_failed_review/receipt.json"
                    ),
                )

        with tempfile.TemporaryDirectory() as directory:
            bridge = CodexHostBridge(e2n_runs_root=Path(directory))
            intent = bridge.prepare_intent(text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIScientificReviewClient",
                _FailedProvider,
            ):
                result = bridge.run_openai_scientific_review(
                    text,
                    "host-failed-review",
                    intent,
                    selected_nodes,
                )

        self.assertEqual(result["status"], "SCIENTIFIC_REVIEW_PROVIDER_CALL_FAILED")
        self.assertEqual(result["call_id"], "provider_call_failed_review")
        self.assertEqual(result["provider_call"]["status"], "FAILED")
        self.assertIn("receipt.json", result["receipt_path"])

    def test_openai_scientific_review_host_returns_configuration_error(self) -> None:
        text = "请系统研究 NEPC 的定义与分层。"
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__definition_context",
                "question": "当前任务中如何定义并分层 NEPC？",
                "why_included": "定义疾病实体是后续研究的前提。",
                "selection_reason": "该节点直接限定研究对象。",
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            bridge = CodexHostBridge(e2n_runs_root=Path(directory))
            intent = bridge.prepare_intent(text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIScientificReviewClient",
                side_effect=OpenAIProviderConfigurationError("missing API key"),
            ):
                result = bridge.run_openai_scientific_review(
                    text,
                    "host-review-no-key",
                    intent,
                    selected_nodes,
                )

        self.assertEqual(
            result["status"],
            "SCIENTIFIC_REVIEW_PROVIDER_CONFIGURATION_ERROR",
        )
        self.assertNotIn("provider_call", result)

    def test_persist_task_decomposition_bundle_rebuilds_exact_approved_sources(
        self,
    ) -> None:
        text = "请系统研究 NEPC 的定义与分层。"
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__definition_context",
                "question": "当前任务中如何定义并分层 NEPC？",
                "why_included": "定义疾病实体是后续研究的前提。",
                "selection_reason": "该节点直接限定研究对象。",
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bridge = CodexHostBridge(e2n_runs_root=root)
            intent = bridge.prepare_intent(text)["candidate_intent"]
            prepared = bridge.prepare_scientific_review(
                text,
                intent,
                selected_nodes,
            )
            review_payload = _approved_review_payload(
                prepared["research_question_graph"]["nodes"]
            )

            result = bridge.persist_task_decomposition_bundle(
                text,
                "e2n-host-decomposition",
                intent,
                selected_nodes,
                review_payload,
            )

            self.assertEqual(result["status"], "TASK_DECOMPOSITION_BUNDLE_PERSISTED")
            self.assertEqual(result["source_type"], "LIVE_PIPELINE")
            self.assertEqual(
                result["graph_id"],
                prepared["research_question_graph"]["graph_id"],
            )
            schema = json.loads(
                (
                    Path(__file__).resolve().parents[2]
                    / "schemas"
                    / "research_task_delivery_scope_proposal.schema.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(result["proposal_contract"]["json_schema"], schema)
            self.assertEqual(
                result["proposal_contract"]["eligible_question_node_ids"],
                [
                    node["node_id"]
                    for node in prepared["research_question_graph"]["nodes"]
                ],
            )
            self.assertTrue(
                (
                    root
                    / result["artifact_index_artifact"]["relative_path"]
                ).is_file()
            )

    def test_initial_scope_host_chain_reaches_approved_without_mutating_contract(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "e2n-host-positive",
            )
            bridge = CodexHostBridge(e2n_runs_root=root)

            proposed = bridge.propose_initial_delivery_scope(
                plan.task_id,
                bundle.decomposition_bundle_id,
                _proposal(graph, plan),
            )
            prepared = bridge.prepare_delivery_scope_approval(
                plan.task_id,
                proposed["delivery_scope_contract_id"],
            )
            reviewed = bridge.finalize_delivery_scope_review(
                plan.task_id,
                prepared["workflow_id"],
                _review(),
            )
            decided = bridge.confirm_delivery_scope_decision(
                plan.task_id,
                prepared["workflow_id"],
                _decision(),
            )

            self.assertEqual(proposed["status"], "DELIVERY_SCOPE_CONTRACT_PERSISTED")
            self.assertEqual(
                prepared["status"],
                "DELIVERY_SCOPE_INDEPENDENT_REVIEW_REQUIRED",
            )
            self.assertEqual(
                reviewed["status"],
                "RESEARCHER_DELIVERY_SCOPE_DECISION_REQUIRED",
            )
            self.assertEqual(decided["status"], "DELIVERY_SCOPE_APPROVED")
            self.assertTrue(decided["can_enter_e2o"])
            self.assertFalse(decided["can_mark_research_task_complete"])
            stored = DeliveryScopeContractStore(root).load(
                task_id=plan.task_id,
                delivery_scope_contract_id=proposed[
                    "delivery_scope_contract_id"
                ],
            )
            self.assertEqual(stored.contract["status"], "PROPOSED")
            self.assertIsNone(stored.contract["approved_by"])

    def test_successor_scope_host_chain_requires_new_independent_approval(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "e2n-host-successor",
            )
            bridge = CodexHostBridge(e2n_runs_root=root)
            proposal = _proposal(graph, plan)
            initial = bridge.propose_initial_delivery_scope(
                plan.task_id,
                bundle.decomposition_bundle_id,
                proposal,
            )
            initial_prepared = bridge.prepare_delivery_scope_approval(
                plan.task_id,
                initial["delivery_scope_contract_id"],
            )
            bridge.finalize_delivery_scope_review(
                plan.task_id,
                initial_prepared["workflow_id"],
                _review(),
            )
            parent_terminal = bridge.confirm_delivery_scope_decision(
                plan.task_id,
                initial_prepared["workflow_id"],
                _decision(),
            )
            parent = DeliveryScopeContractStore(root).load(
                task_id=plan.task_id,
                delivery_scope_contract_id=initial["delivery_scope_contract_id"],
            )
            parent_snapshot = copy.deepcopy(parent.contract)
            self.assertEqual(
                bridge.get_delivery_scope_successor(
                    parent.task_id,
                    parent.delivery_scope_contract_id,
                )["status"],
                "NO_DELIVERY_SCOPE_SUCCESSOR",
            )
            semantic_noop = copy.deepcopy(proposal)
            semantic_noop["proposed_by"] = "successor-proposer"
            semantic_noop["proposal_reason"] = "No scientific scope change."
            with self.assertRaisesRegex(E2nHostBridgeError, "semantic no-op"):
                bridge.propose_delivery_scope_successor(
                    parent.task_id,
                    parent.delivery_scope_contract_id,
                    semantic_noop,
                )

            proposed = bridge.propose_delivery_scope_successor(
                parent.task_id,
                parent.delivery_scope_contract_id,
                _reduction(proposal),
            )
            stored_successor = DeliveryScopeContractStore(root).load(
                task_id=parent.task_id,
                delivery_scope_contract_id=proposed["delivery_scope_contract_id"],
            )
            self.assertEqual(stored_successor.contract["status"], "PROPOSED")
            self.assertIsNone(stored_successor.contract["approved_by"])
            reloaded_parent = DeliveryScopeContractStore(root).load(
                task_id=parent.task_id,
                delivery_scope_contract_id=parent.delivery_scope_contract_id,
            )
            self.assertEqual(reloaded_parent.contract, parent_snapshot)
            recovered = bridge.get_delivery_scope_successor(
                parent.task_id,
                parent.delivery_scope_contract_id,
            )
            self.assertEqual(recovered["status"], "DELIVERY_SCOPE_SUCCESSOR_FOUND")
            self.assertEqual(
                recovered["successor"]["delivery_scope_contract_id"],
                proposed["delivery_scope_contract_id"],
            )
            with self.assertRaisesRegex(E2nHostBridgeError, "another successor"):
                bridge.propose_delivery_scope_successor(
                    parent.task_id,
                    parent.delivery_scope_contract_id,
                    _human_acceptance_strengthening(proposal),
                )
            prepared = bridge.prepare_delivery_scope_approval(
                parent.task_id,
                proposed["delivery_scope_contract_id"],
            )
            bridge.finalize_delivery_scope_review(
                parent.task_id,
                prepared["workflow_id"],
                _review(),
            )
            decided = bridge.confirm_delivery_scope_decision(
                parent.task_id,
                prepared["workflow_id"],
                _decision(),
            )

            self.assertEqual(proposed["status"], "DELIVERY_SCOPE_SUCCESSOR_PERSISTED")
            self.assertEqual(proposed["delivery_scope_version"], 2)
            self.assertEqual(
                proposed["parent_delivery_scope_contract_id"],
                parent.delivery_scope_contract_id,
            )
            self.assertEqual(proposed["change_classification"], "SCOPE_REDUCTION")
            self.assertEqual(decided["status"], "DELIVERY_SCOPE_APPROVED")
            self.assertEqual(
                decided["approval_manifest"]["delivery_scope_version"],
                2,
            )
            self.assertEqual(parent_terminal["status"], "DELIVERY_SCOPE_APPROVED")
            third = bridge.propose_delivery_scope_successor(
                parent.task_id,
                proposed["delivery_scope_contract_id"],
                _human_acceptance_strengthening(_reduction(proposal)),
            )
            self.assertEqual(third["delivery_scope_version"], 3)
            self.assertEqual(
                third["parent_delivery_scope_contract_id"],
                proposed["delivery_scope_contract_id"],
            )

    def test_successor_host_rejects_unapproved_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "e2n-host-unapproved-parent",
            )
            bridge = CodexHostBridge(e2n_runs_root=root)
            proposal = _proposal(graph, plan)
            parent = bridge.propose_initial_delivery_scope(
                plan.task_id,
                bundle.decomposition_bundle_id,
                proposal,
            )
            with self.assertRaisesRegex(E2nHostBridgeError, "valid approval terminal"):
                bridge.propose_delivery_scope_successor(
                    plan.task_id,
                    parent["delivery_scope_contract_id"],
                    _reduction(proposal),
                )

    def test_missing_decomposition_bundle_is_wrapped_as_e2n_domain_error(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaises(E2nHostBridgeError),
        ):
            CodexHostBridge(
                e2n_runs_root=Path(directory)
            ).propose_initial_delivery_scope(
                "missing-task",
                "decomposition_1111111111111111",
                {},
            )

    def test_unapproved_scientific_review_cannot_be_frozen(self) -> None:
        text = "请系统研究 NEPC 的定义与分层。"
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__definition_context",
                "question": "当前任务中如何定义并分层 NEPC？",
                "why_included": "定义疾病实体是后续研究的前提。",
                "selection_reason": "该节点直接限定研究对象。",
            }
        ]
        for mutation in ("overall", "dimension"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                bridge = CodexHostBridge(e2n_runs_root=Path(directory))
                intent = bridge.prepare_intent(text)["candidate_intent"]
                graph = bridge.prepare_scientific_review(
                    text,
                    intent,
                    selected_nodes,
                )["research_question_graph"]
                review = _approved_review_payload(graph["nodes"])
                if mutation == "overall":
                    review["overall_recommendation"] = "REVISE"
                else:
                    review["dimension_results"][0]["verdict"] = "FAIL"
                with self.assertRaises(E2nHostBridgeError):
                    bridge.persist_task_decomposition_bundle(
                        text,
                        f"e2n-host-unapproved-{mutation}",
                        intent,
                        selected_nodes,
                        review,
                    )

    def test_product_boundary_enforces_reviewer_and_researcher_separation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "e2n-host-identity",
            )
            bridge = CodexHostBridge(e2n_runs_root=root)
            proposed = bridge.propose_initial_delivery_scope(
                plan.task_id,
                bundle.decomposition_bundle_id,
                _proposal(graph, plan),
            )
            prepared = bridge.prepare_delivery_scope_approval(
                plan.task_id,
                proposed["delivery_scope_contract_id"],
            )
            with self.assertRaises(E2nHostBridgeError):
                bridge.finalize_delivery_scope_review(
                    plan.task_id,
                    prepared["workflow_id"],
                    _review(reviewer_id="delivery-scope-proposer"),
                )
            bridge.finalize_delivery_scope_review(
                plan.task_id,
                prepared["workflow_id"],
                _review(),
            )
            with self.assertRaises(E2nHostBridgeError):
                bridge.confirm_delivery_scope_decision(
                    plan.task_id,
                    prepared["workflow_id"],
                    _decision(researcher_id="independent-scope-reviewer"),
                )

    def test_run_event_conflict_is_wrapped_as_e2n_domain_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "e2n-host-event-conflict",
            )
            bridge = CodexHostBridge(e2n_runs_root=root)
            proposed = bridge.propose_initial_delivery_scope(
                plan.task_id,
                bundle.decomposition_bundle_id,
                _proposal(graph, plan),
            )
            prepared = bridge.prepare_delivery_scope_approval(
                plan.task_id,
                proposed["delivery_scope_contract_id"],
            )
            DeliveryScopeApprovalStore(root).stage_path(
                task_id=plan.task_id,
                workflow_id=prepared["workflow_id"],
                artifact_type="research_task_delivery_scope_approval_packet",
            ).unlink()

            with self.assertRaises(E2nHostBridgeError) as raised:
                bridge.prepare_delivery_scope_approval(
                    plan.task_id,
                    proposed["delivery_scope_contract_id"],
                )

            self.assertIn("Idempotency key", str(raised.exception))

    def test_e2n_runs_root_override_ignores_environment_decoy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            actual = parent / "actual"
            decoy = parent / "decoy"
            with patch.dict(os.environ, {"PCA_RUNS_ROOT": str(decoy)}):
                bundle, graph, plan = _persist_sources_and_plan(
                    actual,
                    "e2n-host-root-isolation",
                )
                bridge = CodexHostBridge(e2n_runs_root=actual)
                proposed = bridge.propose_initial_delivery_scope(
                    plan.task_id,
                    bundle.decomposition_bundle_id,
                    _proposal(graph, plan),
                )
            self.assertEqual(proposed["status"], "DELIVERY_SCOPE_CONTRACT_PERSISTED")
            self.assertFalse(decoy.exists())


class E2nCliTests(unittest.TestCase):
    def _write_json(self, root: Path, name: str, payload: object) -> Path:
        path = root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_persist_task_decomposition_cli_loads_exact_structured_inputs(self) -> None:
        expected = {"status": "TASK_DECOMPOSITION_BUNDLE_PERSISTED"}
        intent = {"intent_id": "intent_1111111111111111"}
        selected_nodes = [{"node_id": "node-a"}]
        scientific_review = {"overall_recommendation": "APPROVE"}
        output = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intent_path = self._write_json(root, "intent.json", intent)
            nodes_path = self._write_json(root, "nodes.json", selected_nodes)
            review_path = self._write_json(root, "review.json", scientific_review)
            with (
                patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
                redirect_stdout(output),
            ):
                bridge.return_value.persist_task_decomposition_bundle.return_value = expected
                exit_code = main(
                    [
                        "persist-task-decomposition",
                        "--task-id",
                        "task-a",
                        "--text",
                        "研究 TP53。",
                        "--intent-file",
                        str(intent_path),
                        "--selected-nodes-file",
                        str(nodes_path),
                        "--scientific-review-file",
                        str(review_path),
                        "--research-intent-provider-call-id",
                        "provider_call_cli_binding",
                        "--question-graph-provider-call-id",
                        "provider_call_cli_graph_binding",
                        "--scientific-review-provider-call-id",
                        "provider_call_cli_review_binding",
                        "--registry-path",
                        str(root / "playbooks.json"),
                        "--runs-root",
                        directory,
                        "--compact",
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        bridge.assert_called_once_with(
            registry_path=Path(directory) / "playbooks.json",
            e2n_runs_root=Path(directory),
        )
        bridge.return_value.persist_task_decomposition_bundle.assert_called_once_with(
            "研究 TP53。",
            "task-a",
            intent,
            selected_nodes,
            scientific_review,
            input_mode="TEXT",
            context="RESEARCH_SESSION",
            research_intent_provider_call_id="provider_call_cli_binding",
            question_graph_provider_call_id="provider_call_cli_graph_binding",
            scientific_review_provider_call_id=(
                "provider_call_cli_review_binding"
            ),
        )

    def test_review_scientific_cli_routes_exact_provider_configuration(self) -> None:
        expected = {"status": "SCIENTIFIC_REVIEW_COMPLETED"}
        intent = {"intent_id": "intent_1111111111111111"}
        selected_nodes = [{"node_id": "node-a"}]
        output = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intent_path = self._write_json(root, "intent.json", intent)
            nodes_path = self._write_json(root, "nodes.json", selected_nodes)
            with (
                patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
                redirect_stdout(output),
            ):
                bridge.return_value.run_openai_scientific_review.return_value = expected
                exit_code = main(
                    [
                        "review-scientific",
                        "--task-id",
                        "task-review",
                        "--text",
                        "研究 TP53。",
                        "--intent-file",
                        str(intent_path),
                        "--selected-nodes-file",
                        str(nodes_path),
                        "--runs-root",
                        directory,
                        "--openai-model",
                        "gpt-5.6-sol",
                        "--openai-reasoning-effort",
                        "high",
                        "--compact",
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        bridge.return_value.run_openai_scientific_review.assert_called_once_with(
            "研究 TP53。",
            "task-review",
            intent,
            selected_nodes,
            input_mode="TEXT",
            context="RESEARCH_SESSION",
            model="gpt-5.6-sol",
            reasoning_effort="high",
            timeout_seconds=120.0,
            max_retries=2,
        )

    def test_scope_cli_commands_route_exact_inputs(self) -> None:
        proposal = {"schema_version": "1.0.0"}
        review = {"reviewer_id": "reviewer-a"}
        decision = {"researcher_id": "researcher-a"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proposal_path = self._write_json(root, "proposal.json", proposal)
            review_path = self._write_json(root, "review.json", review)
            decision_path = self._write_json(root, "decision.json", decision)
            with patch(
                "pca_research_agent.cli.CodexHostBridge",
                autospec=True,
            ) as bridge:
                bridge.return_value.propose_initial_delivery_scope.return_value = {
                    "status": "DELIVERY_SCOPE_CONTRACT_PERSISTED"
                }
                bridge.return_value.propose_delivery_scope_successor.return_value = {
                    "status": "DELIVERY_SCOPE_SUCCESSOR_PERSISTED"
                }
                bridge.return_value.get_delivery_scope_successor.return_value = {
                    "status": "DELIVERY_SCOPE_SUCCESSOR_FOUND"
                }
                bridge.return_value.prepare_delivery_scope_approval.return_value = {
                    "status": "DELIVERY_SCOPE_INDEPENDENT_REVIEW_REQUIRED"
                }
                bridge.return_value.finalize_delivery_scope_review.return_value = {
                    "status": "RESEARCHER_DELIVERY_SCOPE_DECISION_REQUIRED"
                }
                bridge.return_value.confirm_delivery_scope_decision.return_value = {
                    "status": "DELIVERY_SCOPE_APPROVED"
                }
                commands = (
                    [
                        "propose-initial-delivery-scope",
                        "--task-id",
                        "task-a",
                        "--decomposition-bundle-id",
                        "decomposition_1111111111111111",
                        "--proposal-file",
                        str(proposal_path),
                    ],
                    [
                        "propose-delivery-scope-successor",
                        "--task-id",
                        "task-a",
                        "--parent-delivery-scope-contract-id",
                        "delivery_scope_contract_2222222222222222",
                        "--proposal-file",
                        str(proposal_path),
                    ],
                    [
                        "get-delivery-scope-successor",
                        "--task-id",
                        "task-a",
                        "--parent-delivery-scope-contract-id",
                        "delivery_scope_contract_2222222222222222",
                    ],
                    [
                        "prepare-delivery-scope-approval",
                        "--task-id",
                        "task-a",
                        "--delivery-scope-contract-id",
                        "delivery_scope_contract_2222222222222222",
                    ],
                    [
                        "review-delivery-scope",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "delivery_scope_approval_3333333333333333",
                        "--review-file",
                        str(review_path),
                    ],
                    [
                        "decide-delivery-scope",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "delivery_scope_approval_3333333333333333",
                        "--decision-file",
                        str(decision_path),
                    ],
                )
                for command in commands:
                    with redirect_stdout(StringIO()):
                        self.assertEqual(
                            main([*command, "--runs-root", directory, "--compact"]),
                            0,
                        )

        bridge.return_value.propose_initial_delivery_scope.assert_called_once_with(
            "task-a",
            "decomposition_1111111111111111",
            proposal,
        )
        bridge.return_value.propose_delivery_scope_successor.assert_called_once_with(
            "task-a",
            "delivery_scope_contract_2222222222222222",
            proposal,
        )
        bridge.return_value.get_delivery_scope_successor.assert_called_once_with(
            "task-a",
            "delivery_scope_contract_2222222222222222",
        )
        bridge.return_value.prepare_delivery_scope_approval.assert_called_once_with(
            "task-a",
            "delivery_scope_contract_2222222222222222",
        )
        bridge.return_value.finalize_delivery_scope_review.assert_called_once_with(
            "task-a",
            "delivery_scope_approval_3333333333333333",
            review,
        )
        bridge.return_value.confirm_delivery_scope_decision.assert_called_once_with(
            "task-a",
            "delivery_scope_approval_3333333333333333",
            decision,
        )

    def test_selected_nodes_file_must_be_an_array_of_objects(self) -> None:
        stderr = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intent_path = self._write_json(root, "intent.json", {})
            nodes_path = self._write_json(root, "nodes.json", {})
            review_path = self._write_json(root, "review.json", {})
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "persist-task-decomposition",
                        "--task-id",
                        "task-a",
                        "--text",
                        "研究 TP53。",
                        "--intent-file",
                        str(intent_path),
                        "--selected-nodes-file",
                        str(nodes_path),
                        "--scientific-review-file",
                        str(review_path),
                    ]
                )
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Selected nodes must be a JSON array", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_blocked_dispatch_returns_two_with_structured_payload(self) -> None:
        output = StringIO()
        stderr = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intent_path = self._write_json(root, "intent.json", {})
            nodes_path = self._write_json(root, "nodes.json", [])
            review_path = self._write_json(root, "review.json", {})
            with redirect_stdout(output), redirect_stderr(stderr):
                exit_code = main(
                    [
                        "persist-task-decomposition",
                        "--task-id",
                        "task-out-of-scope",
                        "--text",
                        "一个患者的 PSA 升高，我应该给他用什么药？",
                        "--intent-file",
                        str(intent_path),
                        "--selected-nodes-file",
                        str(nodes_path),
                        "--scientific-review-file",
                        str(review_path),
                        "--runs-root",
                        directory,
                        "--compact",
                    ]
                )
        self.assertEqual(exit_code, 2)
        self.assertEqual(json.loads(output.getvalue())["status"], "HOST_BRIDGE_BLOCKED")
        self.assertEqual(stderr.getvalue(), "")

    def test_e2n_domain_failure_returns_one_without_traceback(self) -> None:
        stderr = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proposal_path = self._write_json(root, "proposal.json", {})
            with (
                patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
                redirect_stderr(stderr),
            ):
                bridge.return_value.propose_initial_delivery_scope.side_effect = (
                    E2nHostBridgeError("decomposition bundle is missing")
                )
                exit_code = main(
                    [
                        "propose-initial-delivery-scope",
                        "--task-id",
                        "task-a",
                        "--decomposition-bundle-id",
                        "decomposition_1111111111111111",
                        "--proposal-file",
                        str(proposal_path),
                        "--runs-root",
                        directory,
                    ]
                )
        self.assertEqual(exit_code, 1)
        self.assertIn("decomposition bundle is missing", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("usage:", stderr.getvalue())

    def test_unexpected_programming_error_is_not_swallowed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proposal_path = self._write_json(root, "proposal.json", {})
            with patch(
                "pca_research_agent.cli.CodexHostBridge",
                autospec=True,
            ) as bridge:
                bridge.return_value.propose_initial_delivery_scope.side_effect = TypeError(
                    "programming defect"
                )
                with self.assertRaisesRegex(TypeError, "programming defect"):
                    main(
                        [
                            "propose-initial-delivery-scope",
                            "--task-id",
                            "task-a",
                            "--decomposition-bundle-id",
                            "decomposition_1111111111111111",
                            "--proposal-file",
                            str(proposal_path),
                            "--runs-root",
                            directory,
                        ]
                    )

    def test_successor_cli_separates_input_and_domain_failures(self) -> None:
        stderr = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            malformed = root / "malformed.json"
            malformed.write_text("{", encoding="utf-8")
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "propose-delivery-scope-successor",
                        "--task-id",
                        "task-a",
                        "--parent-delivery-scope-contract-id",
                        "delivery_scope_contract_2222222222222222",
                        "--proposal-file",
                        str(malformed),
                    ]
                )
            self.assertEqual(raised.exception.code, 2)
            self.assertNotIn("Traceback", stderr.getvalue())

            valid = self._write_json(root, "proposal.json", {})
            stderr = StringIO()
            with (
                patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
                redirect_stderr(stderr),
            ):
                bridge.return_value.propose_delivery_scope_successor.side_effect = (
                    E2nHostBridgeError("parent already has another successor")
                )
                exit_code = main(
                    [
                        "propose-delivery-scope-successor",
                        "--task-id",
                        "task-a",
                        "--parent-delivery-scope-contract-id",
                        "delivery_scope_contract_2222222222222222",
                        "--proposal-file",
                        str(valid),
                    ]
                )
            self.assertEqual(exit_code, 1)
            self.assertIn("another successor", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
