from __future__ import annotations

import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jsonschema

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistration,
    AnalysisWorkflowRegistry,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.composer import (
    QuestionGraphCompositionError,
)
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class CodexHostBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bridge = CodexHostBridge()
        self.text = "请系统研究 NEPC 的特征。"

    def test_custom_workflow_registry_requires_its_capability_registry(self) -> None:
        workflow_registry = AnalysisWorkflowRegistry(CapabilityRegistry())

        with self.assertRaisesRegex(ValueError, "requires its CapabilityRegistry"):
            CodexHostBridge(workflow_registry=workflow_registry)

    def test_custom_playbook_registry_is_shared_by_all_host_dependencies(self) -> None:
        with TemporaryDirectory() as directory:
            registry_path = Path(directory) / "playbooks"
            shutil.copytree(
                PROJECT_ROOT / "registry" / "research_playbooks",
                registry_path,
            )

            bridge = CodexHostBridge(registry_path=registry_path)

            self.assertEqual(
                bridge._capability_registry.playbook_registry_path.resolve(),
                registry_path.resolve(),
            )
            self.assertIs(
                bridge._research_task_coordinator()._capability_registry,
                bridge._capability_registry,
            )

    def test_prepare_intent_preserves_hard_gate(self) -> None:
        result = self.bridge.prepare_intent("一个患者的 PSA 最近升高，我该给他用什么药？")
        self.assertEqual(result["status"], "HOST_BRIDGE_BLOCKED")
        self.assertEqual(result["dispatch"]["status"], "OUT_OF_SCOPE")
        self.assertNotIn("candidate_intent", result)

    def test_prepare_intent_returns_complete_review_candidate(self) -> None:
        result = self.bridge.prepare_intent(self.text)
        self.assertEqual(result["status"], "INTENT_REVIEW_REQUIRED")
        intent = result["candidate_intent"]
        self.assertEqual(intent["context"]["subtype"]["values"], ("NEPC",))
        self.assertEqual(
            set(intent["context"]),
            {
                "disease",
                "disease_stage",
                "subtype",
                "specimen_site",
                "treatment_context",
                "species_model",
                "comparator",
                "clinical_endpoint",
                "time_origin",
                "analysis_unit",
                "data_modality",
                "biological_compartment",
            },
        )

    def test_host_corrected_intent_is_validated_before_question_selection(self) -> None:
        intent = self.bridge.prepare_intent(self.text)["candidate_intent"]
        intent["confidence"] = 4.2
        with self.assertRaisesRegex(ValueError, "confidence"):
            self.bridge.get_question_candidates(self.text, intent)

    def test_question_candidates_come_from_selected_playbooks(self) -> None:
        intent = self.bridge.prepare_intent(self.text)["candidate_intent"]
        result = self.bridge.get_question_candidates(self.text, intent)
        self.assertEqual(result["status"], "QUESTION_SELECTION_REQUIRED")
        self.assertEqual(
            [item["playbook_id"] for item in result["selected_playbooks"]],
            ["pca.disease_entity.nepc_characteristics"],
        )
        self.assertEqual(len(result["candidate_nodes"]), 9)

    def test_finalize_closes_dependencies_and_marks_structured_source(self) -> None:
        intent = self.bridge.prepare_intent(self.text)["candidate_intent"]
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__lineage_evolution",
                "question": "哪些证据能够区分 NEPC 谱系状态与真实谱系转变？",
                "why_included": "用户要求系统研究 NEPC，而谱系演变是核心研究轴。",
                "selection_reason": "该节点直接回答疾病演变问题。",
            }
        ]
        graph = self.bridge.finalize_decomposition(
            self.text,
            intent,
            selected_nodes,
        )
        self.assertEqual(graph["source"], "STRUCTURED_MODEL")
        self.assertEqual(
            {node["node_id"] for node in graph["nodes"]},
            {
                "disease_entity_nepc_characteristics__definition_context",
                "disease_entity_nepc_characteristics__lineage_evolution",
            },
        )

    def test_graph_id_changes_when_host_question_changes(self) -> None:
        intent = self.bridge.prepare_intent(self.text)["candidate_intent"]
        selected = {
            "node_id": "disease_entity_nepc_characteristics__definition_context",
            "question": "如何定义当前任务中的 NEPC？",
            "why_included": "定义研究对象。",
            "selection_reason": "这是后续研究的前提。",
        }
        first = self.bridge.finalize_decomposition(self.text, intent, [selected])
        changed = dict(selected)
        changed["question"] = "如何区分 de novo 与 treatment-emergent NEPC？"
        second = self.bridge.finalize_decomposition(self.text, intent, [changed])
        self.assertNotEqual(first["graph_id"], second["graph_id"])

    def test_finalize_rejects_host_invented_node(self) -> None:
        intent = self.bridge.prepare_intent(self.text)["candidate_intent"]
        with self.assertRaisesRegex(
            QuestionGraphCompositionError,
            "outside retrieved playbooks",
        ):
            self.bridge.finalize_decomposition(
                self.text,
                intent,
                [
                    {
                        "node_id": "invented__axis",
                        "question": "虚构问题",
                        "why_included": "虚构理由",
                        "selection_reason": "虚构选择理由",
                    }
                ],
            )

    def test_prepare_and_finalize_scientific_review(self) -> None:
        intent = self.bridge.prepare_intent(self.text)["candidate_intent"]
        selected_nodes = [
            {
                "node_id": "disease_entity_nepc_characteristics__definition_context",
                "question": "当前任务中如何定义并分层 NEPC？",
                "why_included": "定义疾病实体是后续研究轴的前提。",
                "selection_reason": "该节点直接限定研究对象。",
            }
        ]
        prepared = self.bridge.prepare_scientific_review(
            self.text,
            intent,
            selected_nodes,
        )
        self.assertEqual(prepared["status"], "SCIENTIFIC_REVIEW_REQUIRED")
        graph = prepared["research_question_graph"]
        review_payload = {
            "overall_recommendation": "APPROVE",
            "dimension_results": [
                {
                    "dimension": dimension,
                    "verdict": "PASS",
                    "rationale": f"{dimension} passes for this focused graph.",
                    "affected_node_ids": [],
                }
                for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
            ],
            "node_reviews": [
                {
                    "node_id": node["node_id"],
                    "verdict": "KEEP",
                    "rationale": "The node is relevant and bounded.",
                    "revised_question": None,
                }
                for node in graph["nodes"]
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": [],
            "revision_instructions": [],
            "summary": "The focused graph may proceed to capability retrieval.",
        }
        review = self.bridge.finalize_scientific_review(
            self.text,
            intent,
            selected_nodes,
            review_payload,
        )
        self.assertEqual(review["status"], "APPROVED")
        self.assertTrue(review["can_proceed_to_capability_retrieval"])
        retrieval = self.bridge.retrieve_capabilities(
            self.text,
            intent,
            selected_nodes,
            review_payload,
        )
        self.assertEqual(retrieval["status"], "PARTIAL")
        self.assertFalse(retrieval["can_build_plan"])

    def test_unregistered_evidence_plan_returns_read_only_verified_handoff(
        self,
    ) -> None:
        text = "系统研究 TP53 与前列腺癌进展结局的文献证据。"
        with TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            task_id = "tp53-pfs-literature-20260808"
            shutil.copytree(
                PROJECT_ROOT / "runs" / task_id,
                root / task_id,
            )
            capability_registry = CapabilityRegistry()
            workflow_registry = AnalysisWorkflowRegistry(capability_registry)
            bridge = CodexHostBridge(
                e2n_runs_root=root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            intent = bridge.prepare_intent(text)["candidate_intent"]
            candidates = bridge.get_question_candidates(text, intent)
            evidence_node = next(
                node
                for node in candidates["candidate_nodes"]
                if node["axis"] == "evidence_landscape"
            )
            selected_nodes = [
                {
                    "node_id": evidence_node["node_id"],
                    "question": evidence_node["question"],
                    "why_included": evidence_node["why_included"],
                    "selection_reason": "This node defines the literature evidence branch.",
                }
            ]
            prepared = bridge.prepare_scientific_review(
                text,
                intent,
                selected_nodes,
            )
            graph = prepared["research_question_graph"]
            review_payload = {
                "overall_recommendation": "APPROVE",
                "dimension_results": [
                    {
                        "dimension": dimension,
                        "verdict": "PASS",
                        "rationale": f"{dimension} is adequate for this test.",
                        "affected_node_ids": [],
                    }
                    for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
                ],
                "node_reviews": [
                    {
                        "node_id": node["node_id"],
                        "verdict": "KEEP",
                        "rationale": "The node is relevant and bounded.",
                        "revised_question": None,
                    }
                    for node in graph["nodes"]
                ],
                "missing_questions": [],
                "clarification_questions": [],
                "critical_issues": [],
                "warnings": [],
                "revision_instructions": [],
                "summary": "The evidence branch may enter capability retrieval.",
            }
            retrieval = bridge.retrieve_capabilities(
                text,
                intent,
                selected_nodes,
                review_payload,
            )
            match = next(
                item
                for item in retrieval["node_matches"]
                if item["node_id"] == evidence_node["node_id"]
            )
            search = next(
                item
                for item in match["candidates"]
                if item["capability_id"] == "pca.evidence.pubmed_search"
            )
            result = bridge.build_research_plan(
                text,
                task_id,
                intent,
                selected_nodes,
                review_payload,
                [
                    {
                        "node_id": evidence_node["node_id"],
                        "capability_id": search["capability_id"],
                        "version": search["version"],
                    }
                ],
                [f'{search["capability_id"]}@{search["version"]}'],
            )

            self.assertEqual(result["status"], "RESEARCH_PLAN_BLOCKED")
            self.assertEqual(
                result["reason"],
                "PLAN_RUNTIME_REGISTRATION_MISSING",
            )
            self.assertFalse(result["plan_persisted"])
            self.assertFalse(result["can_execute"])
            self.assertEqual(
                result["verified_task_state"]["status"],
                "UPSTREAM_EVIDENCE_BLOCKED",
            )
            self.assertEqual(
                result["verified_task_state"]["next_action"],
                "RESOLVE_METHOD_MATERIAL",
            )
            frontier = result["verified_task_state"]["upstream_frontier"]
            self.assertIsNotNone(frontier)
            self.assertEqual(
                frontier["workflow_id"],
                "method_material_aebbbf18e49661f1",
            )
            self.assertEqual(
                frontier["result_id"],
                "method_material_result_701161b85ffc5919",
            )
            self.assertEqual(
                frontier["source_e2b_workflow_id"],
                "fulltext_fa4e4a65f8a5fc1d",
            )
            self.assertEqual(
                frontier["source_e2b_result_id"],
                "fulltext_result_a41721fb0ad9cf07",
            )
            self.assertEqual(frontier["verified_material_count"], 0)
            self.assertEqual(frontier["unavailable_material_count"], 2)
            self.assertFalse(frontier["can_proceed_to_appraisal_dossier"])
            self.assertTrue(frontier["current_catalog_match"])
            self.assertFalse(
                any(result["verified_task_state"]["permissions"].values())
            )
            self.assertEqual(
                result["unregistered_capabilities"][0]["runtime_status"],
                "PLAN_RUNTIME_REGISTRATION_MISSING",
            )
            self.assertEqual(result["plan_preview"]["status"], "BLOCKED")
            self.assertFalse(result["plan_preview"]["can_execute"])
            self.assertEqual(
                result["plan_preview"]["next_stage"],
                "CAPABILITY_GAP_RESOLUTION",
            )
            schema = json.loads(
                (
                    PROJECT_ROOT / "schemas" / "research_plan_graph.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(result["plan_preview"], schema)
            self.assertFalse((root / task_id / "plans").exists())

            descriptor = next(
                item
                for item in capability_registry.capabilities()
                if item.capability_id == search["capability_id"]
                and item.version == search["version"]
            )
            workflow_registry._registrations = (
                *workflow_registry._registrations,
                AnalysisWorkflowRegistration(
                    cli_name="test-pubmed-search",
                    workflow_id=descriptor.capability_id,
                    workflow_version=descriptor.version,
                    capability_id=descriptor.capability_id,
                    capability_version=descriptor.version,
                    adapter=str(descriptor.adapter),
                    factory=lambda: object(),
                ),
            )
            workflow_registry._validate()
            registered_task_id = "evidence-plan-registered-control"
            registered = bridge.build_research_plan(
                text,
                registered_task_id,
                intent,
                selected_nodes,
                review_payload,
                [
                    {
                        "node_id": evidence_node["node_id"],
                        "capability_id": search["capability_id"],
                        "version": search["version"],
                    }
                ],
                [f'{search["capability_id"]}@{search["version"]}'],
            )
            self.assertEqual(registered["status"], "RESEARCH_PLAN_PERSISTED")
            self.assertTrue((root / registered_task_id / "plans").is_dir())

    def test_prepare_analysis_result_admission_routes_to_e2h_runtime(self) -> None:
        task_id = "m2-spop-erg-tcga-final-20260728"
        analysis_id = "analysis_906e967d8dc00049"
        with TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            shutil.copytree(
                PROJECT_ROOT / "runs" / task_id,
                root / task_id,
            )
            with patch.dict(os.environ, {"PCA_RUNS_ROOT": str(root)}):
                result = self.bridge.prepare_analysis_result_admission(
                    task_id,
                    analysis_id,
                )
        self.assertEqual(
            result["status"],
            "ANALYSIS_RESULT_CLAIM_PROPOSAL_REQUIRED",
        )
        self.assertEqual(
            result["analysis_result_admission_packet"]["normalized_result"]["cohort"]["n_total"],
            494,
        )

    def test_prepare_analysis_result_report_consumption_routes_to_e2i_runtime(
        self,
    ) -> None:
        expected = {"status": "ANALYSIS_RESULT_REPORT_BLOCK_PROPOSAL_REQUIRED"}
        with patch(
            "pca_research_agent.host_bridge.AnalysisResultReportConsumptionWorkflow"
        ) as workflow_class:
            workflow_class.return_value.prepare.return_value = expected
            result = self.bridge.prepare_analysis_result_report_consumption(
                "task-a",
                "claim_record_1111111111111111",
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            record_id="claim_record_1111111111111111",
        )

    def test_prepare_combined_report_routes_both_source_sets_to_e2j(self) -> None:
        expected = {"status": "COMBINED_RESEARCH_REPORT_DRAFT_PROPOSAL_REQUIRED"}
        with patch(
            "pca_research_agent.host_bridge.CombinedResearchReportAssemblyWorkflow"
        ) as workflow_class:
            workflow_class.return_value.prepare.return_value = expected
            result = self.bridge.prepare_combined_research_report_assembly(
                "task-a",
                ["report_consumption_result_1111111111111111"],
                ["analysis_result_consumption_result_2222222222222222"],
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            evidence_consumption_ids=["report_consumption_result_1111111111111111"],
            analysis_consumption_ids=["analysis_result_consumption_result_2222222222222222"],
        )

    def test_prepare_cross_source_inference_routes_e2j_identity_to_e2k(self) -> None:
        expected = {"status": "CROSS_SOURCE_INFERENCE_PROPOSAL_REQUIRED"}
        with patch(
            "pca_research_agent.host_bridge.CrossSourceInferenceAdmissionWorkflow"
        ) as workflow_class:
            workflow_class.return_value.prepare.return_value = expected
            result = self.bridge.prepare_cross_source_inference_admission(
                "task-a",
                "combined_research_report_assembly_1111111111111111",
                "combined_research_report_result_2222222222222222",
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            source_report_workflow_id=("combined_research_report_assembly_1111111111111111"),
            source_report_assembly_id=("combined_research_report_result_2222222222222222"),
        )

    def test_prepare_inference_hypothesis_report_consumption_routes_pair_to_e2l(
        self,
    ) -> None:
        expected = {"status": "INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSAL_REQUIRED"}
        with patch(
            "pca_research_agent.host_bridge.InferenceHypothesisReportConsumptionWorkflow"
        ) as workflow_class:
            workflow_class.return_value.prepare.return_value = expected
            result = self.bridge.prepare_inference_hypothesis_report_consumption(
                "task-a",
                "inference_hypothesis_pair_1111111111111111",
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            pair_id="inference_hypothesis_pair_1111111111111111",
        )

    def test_prepare_integrated_report_routes_e2l_identity_to_e2m(self) -> None:
        expected = {"status": "INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSAL_REQUIRED"}
        with patch(
            "pca_research_agent.host_bridge.IntegratedResearchReportAssemblyWorkflow"
        ) as workflow_class:
            workflow_class.return_value.prepare.return_value = expected
            result = self.bridge.prepare_integrated_research_report_assembly(
                "task-a",
                "inference_hypothesis_consumption_1111111111111111",
                "inference_hypothesis_consumption_result_2222222222222222",
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            source_e2l_workflow_id=(
                "inference_hypothesis_consumption_1111111111111111"
            ),
            source_e2l_consumption_id=(
                "inference_hypothesis_consumption_result_2222222222222222"
            ),
        )

    def test_prepare_task_terminal_routes_exact_e2q_sources(self) -> None:
        expected = {"status": "RESEARCH_TASK_TERMINAL_DECISION_REQUIRED"}
        with patch(
            "pca_research_agent.host_bridge.ResearchTaskTerminalDecisionWorkflow",
            autospec=True,
        ) as workflow_class:
            workflow_class.return_value.prepare.return_value = expected
            result = self.bridge.prepare_research_task_terminal_decision(
                "task-a",
                "coverage_matrix_1111111111111111",
                False,
                "research_task_report_workflow_2222222222222222",
                "research_task_report_result_3333333333333333",
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            coverage_matrix_id="coverage_matrix_1111111111111111",
            report_workflow_id="research_task_report_workflow_2222222222222222",
            report_result_id="research_task_report_result_3333333333333333",
        )

    def test_prepare_task_terminal_requires_explicit_report_binding_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires either"):
            self.bridge.prepare_research_task_terminal_decision(
                "task-a",
                "coverage_matrix_1111111111111111",
                False,
            )

    def test_prepare_task_terminal_rejects_half_report_identity(self) -> None:
        with self.assertRaisesRegex(ValueError, "supplied together"):
            self.bridge.prepare_research_task_terminal_decision(
                "task-a",
                "coverage_matrix_1111111111111111",
                False,
                "research_task_report_workflow_2222222222222222",
            )

    def test_prepare_task_terminal_accepts_explicit_no_report_mode(self) -> None:
        expected = {"status": "RESEARCH_TASK_TERMINAL_DECISION_REQUIRED"}
        with patch(
            "pca_research_agent.host_bridge.ResearchTaskTerminalDecisionWorkflow",
            autospec=True,
        ) as workflow_class:
            workflow_class.return_value.prepare.return_value = expected
            result = self.bridge.prepare_research_task_terminal_decision(
                "task-a",
                "coverage_matrix_1111111111111111",
                True,
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            coverage_matrix_id="coverage_matrix_1111111111111111",
            report_workflow_id=None,
            report_result_id=None,
        )

    def test_decide_task_terminal_routes_exact_researcher_action(self) -> None:
        decision = {
            "researcher_id": "researcher-a",
            "action": "CONTINUE_OR_REPLAN",
            "confirmed_exact_sources_and_contract": True,
            "confirmed_effect_for_this_contract_version": True,
            "confirmed_report_status_gaps_and_limits": False,
            "confirmed_retry_exhausted": False,
            "confirmed_no_viable_alternative": False,
            "confirmed_no_acceptable_partial_deliverable": False,
            "decision_reason": "More execution is required.",
        }
        expected = {"status": "ACTIVE", "terminal_created": False}
        with patch(
            "pca_research_agent.host_bridge.ResearchTaskTerminalDecisionWorkflow",
            autospec=True,
        ) as workflow_class:
            workflow_class.return_value.decide.return_value = expected
            result = self.bridge.decide_research_task_terminal(
                "task-a",
                "research_task_completion_workflow_1111111111111111",
                decision,
            )
        self.assertEqual(result, expected)
        workflow_class.return_value.decide.assert_called_once_with(
            task_id="task-a",
            workflow_id="research_task_completion_workflow_1111111111111111",
            researcher_decision=decision,
        )


if __name__ == "__main__":
    unittest.main()
