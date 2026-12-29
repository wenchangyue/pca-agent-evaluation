from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp.client.stdio import stdio_client

from mcp import ClientSession, StdioServerParameters
from tests.unit.test_focused_plan_compiler import _persist_source, _source

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class McpServerIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_research_planning_tool_stops_without_key_or_write(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            server = StdioServerParameters(
                command=sys.executable,
                args=["-m", "pca_research_agent.mcp_server"],
                cwd=str(PROJECT_ROOT),
                env={
                    **os.environ,
                    "OPENAI_API_KEY": "",
                    "PCA_RUNS_ROOT": directory,
                },
            )
            async with (
                stdio_client(server) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                result = await session.call_tool(
                    "run_openai_research_planning",
                    {
                        "text": "系统研究 TP53 与前列腺癌 PFS 的预后关系。",
                        "task_id": "mcp-research-planning-no-key",
                    },
                )

            self.assertFalse(result.isError, result)
            self.assertIsNotNone(result.structuredContent)
            self.assertEqual(
                result.structuredContent["status"],
                "OPENAI_RESEARCH_PLANNING_PROVIDER_CONFIGURATION_ERROR",
            )
            self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_openai_decomposition_tool_returns_no_key_status_without_write(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            server = StdioServerParameters(
                command=sys.executable,
                args=["-m", "pca_research_agent.mcp_server"],
                cwd=str(PROJECT_ROOT),
                env={
                    **os.environ,
                    "OPENAI_API_KEY": "",
                    "PCA_RUNS_ROOT": directory,
                },
            )
            async with (
                stdio_client(server) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                result = await session.call_tool(
                    "run_openai_decomposition_orchestration",
                    {
                        "text": "系统研究 TP53 与前列腺癌 PFS 的预后关系。",
                        "task_id": "mcp-orchestration-no-key",
                    },
                )

            self.assertFalse(result.isError, result)
            self.assertIsNotNone(result.structuredContent)
            self.assertEqual(
                result.structuredContent["status"],
                "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
            )
            self.assertEqual(list(Path(directory).iterdir()), [])

    async def test_public_data_focused_plan_stops_before_stdio_chain(self) -> None:
        graph, source_review = _source("系统研究 TP53 与前列腺癌 PFS 的预后关系。")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-mcp-positive"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            server = StdioServerParameters(
                command=sys.executable,
                args=["-m", "pca_research_agent.mcp_server"],
                cwd=str(PROJECT_ROOT),
                env={**os.environ, "PCA_RUNS_ROOT": directory},
            )
            async with (
                stdio_client(server) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                proposed_result = await session.call_tool(
                    "propose_focused_plan",
                    {
                        "task_id": task_id,
                        "decomposition_bundle_id": source.decomposition_bundle_id,
                        "selections": [
                            {
                                "node_id": ("single_gene_or_protein__clinical_association"),
                                "capability_id": "pca.survival.tp53_pfs",
                                "version": "0.1.0",
                                "focus_reason": ("Run one exact registered validation slice."),
                            }
                        ],
                        "proposed_by": "planner-agent",
                        "proposal_reason": "Create one honest executable slice.",
                    },
                )
                self.assertTrue(proposed_result.isError)

            self.assertFalse((root / task_id / "focused_plan_candidates").exists())
            self.assertFalse((root / task_id / "focused_plan_reviews").exists())

    async def test_openai_focused_plan_tool_no_key_does_not_create_candidate(
        self,
    ) -> None:
        graph, source_review = _source("系统研究 TP53 与前列腺癌 PFS 的预后关系。")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-mcp-openai-no-key"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            server = StdioServerParameters(
                command=sys.executable,
                args=["-m", "pca_research_agent.mcp_server"],
                cwd=str(PROJECT_ROOT),
                env={
                    **os.environ,
                    "OPENAI_API_KEY": "",
                    "PCA_RUNS_ROOT": directory,
                },
            )
            async with (
                stdio_client(server) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                result = await session.call_tool(
                    "run_openai_focused_plan_proposal",
                    {
                        "task_id": task_id,
                        "decomposition_bundle_id": source.decomposition_bundle_id,
                    },
                )
                orchestrated_result = await session.call_tool(
                    "run_openai_focused_plan_orchestration",
                    {
                        "task_id": task_id,
                        "decomposition_bundle_id": source.decomposition_bundle_id,
                    },
                )

            self.assertFalse(result.isError, result)
            self.assertEqual(
                result.structuredContent["status"],
                "OPENAI_FOCUSED_PLAN_PROPOSAL_NOT_READY",
            )
            self.assertEqual(
                result.structuredContent["dataset_audit_verification_status"],
                "NOT_IMPLEMENTED",
            )
            self.assertFalse(orchestrated_result.isError, orchestrated_result)
            self.assertEqual(
                orchestrated_result.structuredContent["status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS",
            )
            self.assertFalse((root / task_id / "provider_calls").exists())
            self.assertFalse((root / task_id / "focused_plan_candidates").exists())

    async def test_stdio_server_lists_and_calls_tools(self) -> None:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "pca_research_agent.mcp_server"],
            cwd=str(PROJECT_ROOT),
        )
        async with (
            stdio_client(server) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            initialized = await session.initialize()
            self.assertEqual(
                initialized.serverInfo.name,
                "Prostate Cancer Research Agent",
            )
            self.assertIn(
                "proposal_contract returned by the bundle step",
                initialized.instructions,
            )
            self.assertIn(
                "may the researcher call confirm_delivery_scope_decision",
                initialized.instructions,
            )
            self.assertIn(
                "E2n approval only opens E2o",
                initialized.instructions,
            )
            self.assertIn(
                "M4k sequence requires a local Direction entry",
                initialized.instructions,
            )
            self.assertIn(
                "capture_execution_coverage_epoch freezes and immediately reverifies",
                initialized.instructions,
            )
            self.assertIn(
                "epoch only opens E2o coverage adjudication",
                initialized.instructions,
            )
            self.assertIn(
                "Any appended plan event makes the epoch non-current",
                initialized.instructions,
            )
            self.assertIn(
                "capture_research_task_report_writing_inputs",
                initialized.instructions,
            )
            self.assertIn(
                "Host computes report_id deterministically",
                initialized.instructions,
            )
            self.assertIn(
                "Only a researcher whose identity differs from both",
                initialized.instructions,
            )
            self.assertIn(
                "does not prove execution coverage",
                initialized.instructions,
            )
            self.assertIn(
                "same proposal_contract.json_schema",
                initialized.instructions,
            )
            self.assertIn(
                "get_delivery_scope_successor before retrying",
                initialized.instructions,
            )
            self.assertIn(
                "call get_focused_plan_compilation before retrying",
                initialized.instructions,
            )
            self.assertIn(
                "never treat it as full ResearchTask scope",
                initialized.instructions,
            )
            self.assertIn(
                "run_openai_focused_plan_proposal",
                initialized.instructions,
            )
            self.assertIn(
                "run_openai_research_planning",
                initialized.instructions,
            )
            self.assertIn(
                "recommend_openai_replan",
                initialized.instructions,
            )
            self.assertIn(
                "prepare_replan_candidate_authoring",
                initialized.instructions,
            )
            self.assertIn(
                "propose_replan_candidate",
                initialized.instructions,
            )
            self.assertIn(
                "confirm_replan_researcher_decision",
                initialized.instructions,
            )
            self.assertIn(
                "authorize_replan_successor",
                initialized.instructions,
            )
            self.assertIn(
                "Call prepare_focused_delivery_scope",
                initialized.instructions,
            )
            self.assertIn(
                "prepare_evidence_plan_researcher_approval",
                initialized.instructions,
            )
            self.assertIn(
                "Ordinary continuation, an LLM, or an earlier scientific review",
                initialized.instructions,
            )
            self.assertIn(
                "persist_evidence_plan_v5",
                initialized.instructions,
            )
            self.assertIn(
                "prepare_deployment_identity_policy_selection",
                initialized.instructions,
            )
            self.assertIn(
                "there is no current tool for accepting an operator decision",
                initialized.instructions,
            )
            self.assertIn(
                "inspect_identity_adapter_verification_readiness",
                initialized.instructions,
            )
            self.assertIn(
                "decide_research_task_evidence_network",
                initialized.instructions,
            )
            self.assertIn(
                "task-facing M4i sequence",
                initialized.instructions,
            )
            self.assertIn(
                "record_research_task_relevance_attempt_failure",
                initialized.instructions,
            )

            tools = await session.list_tools()
            self.assertEqual(
                {tool.name for tool in tools.tools},
                {
                    "advance_research_plan_execution",
                    "confirm_local_data_use",
                    "fetch_public_recipe_inputs",
                    "execute_task_recipe",
                    "find_data_resources",
                    "inspect_research_task_execution",
                    "prepare_analysis_recipe",
                    "prepare_task_analysis_inputs",
                    "research_plan_delivery_handoff",
                    "research_task_intake",
                    "pca_next_step",
                    "pca_workflow_guide",
                    "pca_find_data",
                    "pca_skills",
                    "pca_check_independence",
                    "pca_lookup",
                    "pca_check_deliverable",
                    "pca_run_analysis",
                    "research_task_plan",
                    "resume_research_task_planning",
                    "revise_unified_research_plan",
                    "select_research_tools",
                    "summarize_recipe_result",
                    "render_recipe_figures",
                    "render_recipe_report",
                    "start_research_task",
                    "get_research_task_state",
                    "advance_research_task",
                    "prepare_research_task_model_action",
                    "adopt_research_task_model_action_result",
                    "prepare_research_task_evidence_entry",
                    "adopt_research_task_evidence_entry",
                    "decide_research_task_evidence_network",
                    "execute_research_task_evidence_search_citation",
                    "resume_research_task_evidence_network_attempt",
                    "prepare_research_task_relevance_entry",
                    "decide_research_task_relevance_model_access",
                    "cancel_research_task_relevance_model_access",
                    "prepare_research_task_relevance_proposal_action",
                    "record_research_task_relevance_proposal_result",
                    "prepare_research_task_relevance_scientific_review_action",
                    "record_research_task_relevance_scientific_review_result",
                    "decide_research_task_relevance_result",
                    "record_research_task_relevance_attempt_failure",
                    "prepare_research_task_explicit_claim_entry",
                    "decide_research_task_explicit_claim_model_access",
                    "cancel_research_task_explicit_claim_model_access",
                    "prepare_research_task_explicit_claim_proposal_action",
                    "record_research_task_explicit_claim_proposal_result",
                    "prepare_research_task_explicit_claim_formulation_review_action",
                    "record_research_task_explicit_claim_formulation_review_result",
                    "decide_research_task_explicit_claim_result",
                    "record_research_task_explicit_claim_attempt_failure",
                    "prepare_research_task_claim_direction_entry",
                    "decide_research_task_claim_direction_model_access",
                    "cancel_research_task_claim_direction_model_access",
                    "prepare_research_task_claim_direction_proposal_action",
                    "record_research_task_claim_direction_proposal_result",
                    "prepare_research_task_claim_direction_review_action",
                    "record_research_task_claim_direction_review_result",
                    "decide_research_task_claim_direction_result",
                    "record_research_task_claim_direction_attempt_failure",
                    "dispatch_research_input",
                    "prepare_research_intent",
                    "get_question_candidates",
                    "run_openai_decomposition_orchestration",
                    "run_openai_research_planning",
                    "run_openai_question_graph_composition",
                    "finalize_scientific_decomposition",
                    "prepare_scientific_review",
                    "run_openai_scientific_review",
                    "finalize_scientific_review",
                    "retrieve_capabilities",
                    "build_research_plan",
                    "persist_task_decomposition_bundle",
                    "propose_focused_plan",
                    "propose_evidence_entry",
                    "run_openai_focused_plan_proposal",
                    "run_openai_focused_plan_orchestration",
                    "recommend_openai_replan",
                    "prepare_replan_candidate_authoring",
                    "propose_replan_candidate",
                    "prepare_replan_review",
                    "submit_replan_review",
                    "confirm_replan_researcher_decision",
                    "authorize_replan_successor",
                    "run_openai_focused_plan_review",
                    "finalize_focused_plan_review",
                    "finalize_evidence_entry_review",
                    "confirm_focused_plan_decision",
                    "get_focused_plan_compilation",
                    "prepare_focused_delivery_scope",
                    "propose_focused_delivery_scope",
                    "propose_initial_delivery_scope",
                    "propose_delivery_scope_successor",
                    "get_delivery_scope_successor",
                    "prepare_delivery_scope_approval",
                    "finalize_delivery_scope_review",
                    "confirm_delivery_scope_decision",
                    "capture_execution_coverage_epoch",
                    "adjudicate_execution_coverage",
                    "capture_research_task_report_writing_inputs",
                    "submit_research_task_report_proposal",
                    "finalize_research_task_report_review",
                    "confirm_research_task_report_decision",
                    "propose_capability_update",
                    "search_pubmed",
                    "verify_pubmed_citations",
                    "prepare_pubmed_relevance_screening",
                    "submit_pubmed_relevance_proposal",
                    "finalize_pubmed_relevance_review",
                    "prepare_pubmed_explicit_claim_binding",
                    "submit_pubmed_explicit_claim_proposal",
                    "finalize_pubmed_explicit_claim_review",
                    "prepare_pubmed_claim_direction_screening",
                    "submit_pubmed_claim_direction_proposal",
                    "finalize_pubmed_claim_direction_review",
                    "prepare_evidence_plan_scientific_review",
                    "submit_evidence_plan_scientific_review_proposal",
                    "finalize_evidence_plan_scientific_review",
                    "get_current_evidence_plan_scientific_review",
                    "prepare_evidence_plan_researcher_approval",
                    "confirm_evidence_plan_researcher_decision",
                    "get_current_evidence_plan_researcher_approval_check",
                    "get_current_evidence_plan_researcher_decision",
                    "prepare_evidence_plan_v5_persistence",
                    "persist_evidence_plan_v5",
                    "get_current_evidence_plan_v5",
                    "prepare_evidence_completion_materialization_validation",
                    "persist_evidence_completion_materialization_validation",
                    "get_current_evidence_completion_materialization_validation",
                    "get_deployment_identity_assurance_policy_catalog",
                    "prepare_deployment_identity_policy_selection",
                    "inspect_identity_adapter_verification_readiness",
                    "prepare_pubmed_evidence_appraisal",
                    "submit_pubmed_evidence_appraisal_proposal",
                    "finalize_pubmed_evidence_appraisal_review",
                    "materialize_pubmed_full_text_appraisal_inputs",
                    "materialize_official_appraisal_method_materials",
                    "prepare_external_prognostic_appraisal_import",
                    "submit_external_appraisal_assessor_one",
                    "submit_external_appraisal_assessor_two",
                    "submit_external_appraisal_adjudication",
                    "recheck_external_appraisal_import",
                    "submit_external_appraisal_scientific_review",
                    "confirm_external_appraisal_researcher_decision",
                    "get_current_external_appraisal_import_state",
                    "prepare_appraisal_dossier_section_selection",
                    "materialize_appraisal_dossier_context",
                    "submit_appraisal_dossier_proposal",
                    "finalize_appraisal_dossier_review",
                    "confirm_appraisal_target",
                    "prepare_robins_e_domain_section_selection",
                    "materialize_robins_e_domain_context",
                    "read_robins_e_domain_method_context",
                    "submit_robins_e_assessor_one_draft",
                    "submit_robins_e_assessor_two_draft",
                    "prepare_robins_e_domain_adjudication",
                    "read_robins_e_adjudication_method_context",
                    "submit_robins_e_adjudication_proposal",
                    "finalize_robins_e_researcher_adjudication",
                    "prepare_body_of_evidence_assembly",
                    "submit_body_of_evidence_assembly_proposal",
                    "finalize_body_of_evidence_assembly_review",
                    "confirm_body_of_evidence_assembly",
                    "prepare_evidence_synthesis",
                    "execute_evidence_synthesis",
                    "submit_evidence_synthesis_interpretation",
                    "finalize_evidence_synthesis_review",
                    "confirm_evidence_synthesis",
                    "prepare_grade_certainty_assessment",
                    "submit_grade_certainty_proposal",
                    "finalize_grade_certainty_review",
                    "confirm_grade_certainty_assessment",
                    "prepare_claim_ledger_admission",
                    "submit_claim_record_proposal",
                    "finalize_claim_admission_review",
                    "confirm_claim_ledger_admission",
                    "prepare_analysis_result_admission",
                    "submit_analysis_result_claim_proposal",
                    "finalize_analysis_result_admission_review",
                    "confirm_analysis_result_admission",
                    "prepare_analysis_result_report_consumption",
                    "submit_analysis_result_report_block_proposal",
                    "finalize_analysis_result_report_block_review",
                    "confirm_analysis_result_report_block",
                    "prepare_claim_ledger_report_consumption",
                    "submit_report_evidence_block_proposal",
                    "finalize_report_evidence_block_review",
                    "confirm_report_evidence_block",
                    "prepare_research_report_assembly",
                    "submit_research_report_draft",
                    "finalize_research_report_review",
                    "confirm_research_report",
                    "prepare_combined_research_report_assembly",
                    "submit_combined_research_report_draft",
                    "finalize_combined_research_report_review",
                    "confirm_combined_research_report",
                    "prepare_cross_source_inference_admission",
                    "submit_cross_source_inference_proposal",
                    "finalize_cross_source_inference_review",
                    "confirm_cross_source_inference_admission",
                    "prepare_inference_hypothesis_report_consumption",
                    "submit_inference_hypothesis_report_block_proposal",
                    "finalize_inference_hypothesis_report_block_review",
                    "confirm_inference_hypothesis_report_block",
                    "prepare_integrated_research_report_assembly",
                    "submit_integrated_research_report_draft",
                    "finalize_integrated_research_report_review",
                    "confirm_integrated_research_report",
                    "get_research_task_completion_state",
                    "prepare_research_task_terminal_decision",
                    "decide_research_task_terminal",
                },
            )
            pubmed_tool = next(tool for tool in tools.tools if tool.name == "search_pubmed")
            self.assertIn("task_id", pubmed_tool.inputSchema["required"])
            citation_tool = next(
                tool for tool in tools.tools if tool.name == "verify_pubmed_citations"
            )
            self.assertEqual(
                set(citation_tool.inputSchema["required"]),
                {"task_id", "evidence_manifest_id"},
            )
            network_action_requirements = {
                "decide_research_task_evidence_network": {
                    "task_id",
                    "expected_control_revision",
                    "evidence_entry_bundle_id",
                    "researcher_decision",
                },
                "execute_research_task_evidence_search_citation": {
                    "task_id",
                    "expected_control_revision",
                    "expected_execution_release_sha256",
                },
                "resume_research_task_evidence_network_attempt": {
                    "task_id",
                    "expected_control_revision",
                    "expected_action_key_sha256",
                },
            }
            for name, required in network_action_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)
            rejected_network_extra = await session.call_tool(
                "execute_research_task_evidence_search_citation",
                {
                    "task_id": "m4g-extra-field",
                    "expected_control_revision": 1,
                    "expected_execution_release_sha256": "a" * 64,
                    "query": "must not be accepted",
                },
            )
            self.assertTrue(rejected_network_extra.isError)
            update_tool = next(
                tool for tool in tools.tools if tool.name == "propose_capability_update"
            )
            self.assertEqual(
                set(update_tool.inputSchema["required"]),
                {"task_id", "candidate_request"},
            )
            relevance_tool = next(
                tool for tool in tools.tools if tool.name == "prepare_pubmed_relevance_screening"
            )
            self.assertEqual(
                set(relevance_tool.inputSchema["required"]),
                {
                    "task_id",
                    "evidence_manifest_id",
                    "citation_verification_id",
                    "research_question_graph_id",
                    "research_question_node_id",
                    "research_question",
                },
            )
            direction_tool = next(
                tool
                for tool in tools.tools
                if tool.name == "prepare_pubmed_claim_direction_screening"
            )
            self.assertEqual(
                set(direction_tool.inputSchema["required"]),
                {
                    "task_id",
                    "claim_binding_workflow_id",
                    "claim_binding_id",
                    "claim_id",
                },
            )
            explicit_claim_tool = next(
                tool for tool in tools.tools if tool.name == "prepare_pubmed_explicit_claim_binding"
            )
            self.assertEqual(
                set(explicit_claim_tool.inputSchema["required"]),
                {
                    "task_id",
                    "relevance_workflow_id",
                    "relevance_screening_id",
                },
            )
            appraisal_tool = next(
                tool for tool in tools.tools if tool.name == "prepare_pubmed_evidence_appraisal"
            )
            self.assertEqual(
                set(appraisal_tool.inputSchema["required"]),
                {
                    "task_id",
                    "direction_workflow_id",
                    "direction_screening_id",
                },
            )
            materialization_validation_requirements = {
                "prepare_evidence_completion_materialization_validation": {
                    "task_id",
                    "plan_id",
                    "work_node_id",
                    "completion_import_researcher_decision_id",
                },
                "persist_evidence_completion_materialization_validation": {
                    "task_id",
                    "plan_id",
                    "work_node_id",
                    "completion_import_researcher_decision_id",
                },
                "get_current_evidence_completion_materialization_validation": {
                    "task_id",
                    "materialization_validation_id",
                },
            }
            for name, required in materialization_validation_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)
            identity_selection_requirements = {
                "prepare_deployment_identity_policy_selection": {
                    "deployment_instance_id",
                    "selected_profile_id",
                },
                "inspect_identity_adapter_verification_readiness": {
                    "adapter_id",
                    "selected_profile_id",
                },
            }
            for name, required in identity_selection_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)
                    self.assertEqual(set(tool.inputSchema["properties"]), required)
                    self.assertFalse(tool.inputSchema["additionalProperties"])
            rejected_identity_selection = await session.call_tool(
                "prepare_deployment_identity_policy_selection",
                {
                    "deployment_instance_id": "deployment_mcp_extra_argument",
                    "selected_profile_id": ("identity_profile_local_single_user_0_1_0"),
                    "asserted_assurance": "PHISHING_RESISTANT_MFA_AUTHENTICATED",
                },
            )
            self.assertTrue(rejected_identity_selection.isError)
            rejected_identity_adapter_assertion = await session.call_tool(
                "inspect_identity_adapter_verification_readiness",
                {
                    "adapter_id": "identity_adapter_macos_local_authentication",
                    "selected_profile_id": ("identity_profile_local_single_user_0_1_0"),
                    "verified_assertion": {
                        "verification_status": "VERIFIED",
                    },
                },
            )
            self.assertTrue(rejected_identity_adapter_assertion.isError)
            appraisal_proposal_tool = next(
                tool
                for tool in tools.tools
                if tool.name == "submit_pubmed_evidence_appraisal_proposal"
            )
            self.assertEqual(
                set(appraisal_proposal_tool.inputSchema["required"]),
                {
                    "task_id",
                    "workflow_id",
                    "evidence_appraisal_proposal",
                },
            )
            appraisal_review_tool = next(
                tool
                for tool in tools.tools
                if tool.name == "finalize_pubmed_evidence_appraisal_review"
            )
            self.assertEqual(
                set(appraisal_review_tool.inputSchema["required"]),
                {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
            )
            full_text_tool = next(
                tool
                for tool in tools.tools
                if tool.name == "materialize_pubmed_full_text_appraisal_inputs"
            )
            self.assertEqual(
                set(full_text_tool.inputSchema["required"]),
                {
                    "task_id",
                    "appraisal_workflow_id",
                    "appraisal_id",
                },
            )
            material_tool = next(
                tool
                for tool in tools.tools
                if tool.name == "materialize_official_appraisal_method_materials"
            )
            self.assertEqual(
                set(material_tool.inputSchema["required"]),
                {
                    "task_id",
                    "full_text_workflow_id",
                    "full_text_materialization_id",
                },
            )
            external_import_requirements = {
                "prepare_external_prognostic_appraisal_import": {
                    "task_id",
                    "full_text_workflow_id",
                    "full_text_materialization_id",
                    "intended_use",
                },
                "submit_external_appraisal_assessor_one": {
                    "task_id",
                    "workflow_id",
                    "submission",
                },
                "submit_external_appraisal_assessor_two": {
                    "task_id",
                    "workflow_id",
                    "submission",
                },
                "submit_external_appraisal_adjudication": {
                    "task_id",
                    "workflow_id",
                    "adjudication",
                },
                "recheck_external_appraisal_import": {
                    "task_id",
                    "workflow_id",
                },
                "submit_external_appraisal_scientific_review": {
                    "task_id",
                    "workflow_id",
                    "review",
                },
                "confirm_external_appraisal_researcher_decision": {
                    "task_id",
                    "workflow_id",
                    "decision",
                },
                "get_current_external_appraisal_import_state": {
                    "task_id",
                    "workflow_id",
                },
            }
            for name, required in external_import_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)
            prepare_external = next(
                item
                for item in tools.tools
                if item.name == "prepare_external_prognostic_appraisal_import"
            )
            self.assertEqual(
                prepare_external.inputSchema["properties"]["attempt_number"],
                {
                    "default": 1,
                    "title": "Attempt Number",
                    "type": "integer",
                },
            )
            dossier_requirements = {
                "prepare_appraisal_dossier_section_selection": {
                    "task_id",
                    "method_material_workflow_id",
                    "method_material_resolution_id",
                },
                "materialize_appraisal_dossier_context": {
                    "task_id",
                    "workflow_id",
                    "section_selection",
                },
                "submit_appraisal_dossier_proposal": {
                    "task_id",
                    "workflow_id",
                    "appraisal_dossier_proposal",
                },
                "finalize_appraisal_dossier_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_appraisal_target": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in dossier_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            robins_e_requirements = {
                "prepare_robins_e_domain_section_selection": {
                    "task_id",
                    "dossier_workflow_id",
                    "dossier_id",
                },
                "materialize_robins_e_domain_context": {
                    "task_id",
                    "workflow_id",
                    "section_selection",
                },
                "read_robins_e_domain_method_context": {
                    "task_id",
                    "workflow_id",
                    "domain_id",
                    "assessor_role",
                    "assessment_context_id",
                },
                "submit_robins_e_assessor_one_draft": {
                    "task_id",
                    "workflow_id",
                    "draft",
                },
                "submit_robins_e_assessor_two_draft": {
                    "task_id",
                    "workflow_id",
                    "draft",
                },
                "prepare_robins_e_domain_adjudication": {
                    "task_id",
                    "domain_workflow_id",
                    "draft_bundle_id",
                },
                "read_robins_e_adjudication_method_context": {
                    "task_id",
                    "workflow_id",
                    "scope_id",
                    "adjudicator_id",
                    "adjudication_context_id",
                },
                "submit_robins_e_adjudication_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_robins_e_researcher_adjudication": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in robins_e_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            body_evidence_requirements = {
                "prepare_body_of_evidence_assembly": {
                    "task_id",
                    "adjudication_workflow_id",
                    "adjudication_id",
                },
                "submit_body_of_evidence_assembly_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_body_of_evidence_assembly_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_body_of_evidence_assembly": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in body_evidence_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            synthesis_requirements = {
                "prepare_evidence_synthesis": {
                    "task_id",
                    "body_workflow_id",
                    "assembly_id",
                },
                "execute_evidence_synthesis": {
                    "task_id",
                    "workflow_id",
                },
                "submit_evidence_synthesis_interpretation": {
                    "task_id",
                    "workflow_id",
                    "interpretation",
                },
                "finalize_evidence_synthesis_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_evidence_synthesis": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in synthesis_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            certainty_requirements = {
                "prepare_grade_certainty_assessment": {
                    "task_id",
                    "synthesis_workflow_id",
                    "synthesis_id",
                },
                "submit_grade_certainty_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_grade_certainty_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_grade_certainty_assessment": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in certainty_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            admission_requirements = {
                "prepare_claim_ledger_admission": {
                    "task_id",
                    "certainty_workflow_id",
                    "certainty_id",
                },
                "submit_claim_record_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_claim_admission_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_claim_ledger_admission": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in admission_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            analysis_result_admission_requirements = {
                "prepare_analysis_result_admission": {
                    "task_id",
                    "analysis_id",
                },
                "submit_analysis_result_claim_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_analysis_result_admission_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_analysis_result_admission": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in analysis_result_admission_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            analysis_result_report_requirements = {
                "prepare_analysis_result_report_consumption": {
                    "task_id",
                    "record_id",
                },
                "submit_analysis_result_report_block_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_analysis_result_report_block_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_analysis_result_report_block": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in analysis_result_report_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            report_consumption_requirements = {
                "prepare_claim_ledger_report_consumption": {
                    "task_id",
                    "record_id",
                },
                "submit_report_evidence_block_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_report_evidence_block_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_report_evidence_block": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in report_consumption_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            report_assembly_requirements = {
                "prepare_research_report_assembly": {
                    "task_id",
                    "consumption_ids",
                },
                "submit_research_report_draft": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_research_report_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_research_report": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in report_assembly_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            combined_report_requirements = {
                "prepare_combined_research_report_assembly": {
                    "task_id",
                    "evidence_consumption_ids",
                    "analysis_consumption_ids",
                },
                "submit_combined_research_report_draft": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_combined_research_report_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_combined_research_report": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in combined_report_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            cross_source_inference_requirements = {
                "prepare_cross_source_inference_admission": {
                    "task_id",
                    "source_report_workflow_id",
                    "source_report_assembly_id",
                },
                "submit_cross_source_inference_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_cross_source_inference_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_cross_source_inference_admission": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in cross_source_inference_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            inference_hypothesis_consumption_requirements = {
                "prepare_inference_hypothesis_report_consumption": {
                    "task_id",
                    "pair_id",
                },
                "submit_inference_hypothesis_report_block_proposal": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_inference_hypothesis_report_block_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_inference_hypothesis_report_block": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in inference_hypothesis_consumption_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(
                        set(tool.inputSchema["required"]),
                        required,
                    )

            integrated_report_requirements = {
                "prepare_integrated_research_report_assembly": {
                    "task_id",
                    "source_e2l_workflow_id",
                    "source_e2l_consumption_id",
                },
                "submit_integrated_research_report_draft": {
                    "task_id",
                    "workflow_id",
                    "proposal",
                },
                "finalize_integrated_research_report_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_integrated_research_report": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in integrated_report_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)

            task_terminal_requirements = {
                "get_research_task_completion_state": {"task_id"},
                "prepare_research_task_terminal_decision": {
                    "task_id",
                    "coverage_matrix_id",
                    "confirm_no_approved_e2p_report",
                },
                "decide_research_task_terminal": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in task_terminal_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)

            initial_e2n_requirements = {
                "persist_task_decomposition_bundle": {
                    "text",
                    "task_id",
                    "research_intent",
                    "selected_nodes",
                    "scientific_review",
                },
                "propose_initial_delivery_scope": {
                    "task_id",
                    "decomposition_bundle_id",
                    "proposal",
                },
                "propose_delivery_scope_successor": {
                    "task_id",
                    "parent_delivery_scope_contract_id",
                    "proposal",
                },
                "get_delivery_scope_successor": {
                    "task_id",
                    "parent_delivery_scope_contract_id",
                },
                "prepare_delivery_scope_approval": {
                    "task_id",
                    "delivery_scope_contract_id",
                },
                "finalize_delivery_scope_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_delivery_scope_decision": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in initial_e2n_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)

            focused_plan_requirements = {
                "run_openai_research_planning": {
                    "text",
                    "task_id",
                },
                "propose_focused_plan": {
                    "task_id",
                    "decomposition_bundle_id",
                    "selections",
                    "proposed_by",
                    "proposal_reason",
                },
                "run_openai_focused_plan_proposal": {
                    "task_id",
                    "decomposition_bundle_id",
                },
                "run_openai_focused_plan_orchestration": {
                    "task_id",
                    "decomposition_bundle_id",
                },
                "run_openai_focused_plan_review": {
                    "task_id",
                    "focused_plan_candidate_id",
                },
                "finalize_focused_plan_review": {
                    "task_id",
                    "focused_plan_candidate_id",
                    "scientific_review",
                },
                "confirm_focused_plan_decision": {
                    "task_id",
                    "focused_plan_candidate_id",
                    "focused_plan_review_receipt_id",
                    "researcher_decision",
                },
                "get_focused_plan_compilation": {
                    "task_id",
                    "focused_plan_candidate_id",
                },
            }
            for name, required in focused_plan_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)

            evidence_entry_requirements = {
                "prepare_research_task_evidence_entry": {
                    "task_id",
                    "expected_control_revision",
                    "executor_assertion",
                },
                "propose_evidence_entry": {
                    "task_id",
                    "decomposition_bundle_id",
                    "selected_question_node_id",
                    "query",
                    "retmax",
                    "sort",
                    "query_rationale",
                    "entity_query_clause",
                    "included_concepts",
                    "explicit_exclusions",
                    "unresolved_context_handling",
                    "host_model_action_source_binding",
                },
                "finalize_evidence_entry_review": {
                    "task_id",
                    "candidate",
                    "scientific_review",
                    "reviewer_session_id",
                    "reviewer_assertion",
                },
                "adopt_research_task_evidence_entry": {
                    "task_id",
                    "expected_control_revision",
                    "expected_action_key_sha256",
                    "evidence_entry_bundle_id",
                    "stage_receipts",
                },
            }
            for name, required in evidence_entry_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)

            relevance_requirements = {
                "prepare_research_task_relevance_entry": {"task_id"},
                "decide_research_task_relevance_model_access": {
                    "task_id",
                    "researcher_decision",
                },
                "cancel_research_task_relevance_model_access": {
                    "task_id",
                    "cancellation",
                },
                "prepare_research_task_relevance_proposal_action": {
                    "task_id",
                    "executor_assertion",
                },
                "record_research_task_relevance_proposal_result": {
                    "task_id",
                    "proposal_output",
                    "host_assertion",
                },
                "prepare_research_task_relevance_scientific_review_action": {
                    "task_id",
                    "executor_assertion",
                },
                "record_research_task_relevance_scientific_review_result": {
                    "task_id",
                    "blind_assessment_output",
                    "host_assertion",
                },
                "decide_research_task_relevance_result": {
                    "task_id",
                    "researcher_decision",
                },
                "record_research_task_relevance_attempt_failure": {
                    "task_id",
                    "expected_control_revision",
                    "expected_action_key_sha256",
                    "failure_report",
                },
            }
            for name, required in relevance_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)

            epoch_tool = next(
                item for item in tools.tools if item.name == "capture_execution_coverage_epoch"
            )
            self.assertEqual(
                set(epoch_tool.inputSchema["required"]),
                {"task_id", "delivery_scope_contract_id"},
            )

            coverage_tool = next(
                item for item in tools.tools if item.name == "adjudicate_execution_coverage"
            )
            self.assertEqual(
                set(coverage_tool.inputSchema["required"]),
                {"task_id", "coverage_epoch_id"},
            )

            e2p_requirements = {
                "capture_research_task_report_writing_inputs": {
                    "task_id",
                    "coverage_matrix_id",
                },
                "submit_research_task_report_proposal": {
                    "task_id",
                    "report_writing_packet_id",
                    "proposer_id",
                    "report",
                },
                "finalize_research_task_report_review": {
                    "task_id",
                    "workflow_id",
                    "scientific_review",
                },
                "confirm_research_task_report_decision": {
                    "task_id",
                    "workflow_id",
                    "researcher_decision",
                },
            }
            for name, required in e2p_requirements.items():
                with self.subTest(tool=name):
                    tool = next(item for item in tools.tools if item.name == name)
                    self.assertEqual(set(tool.inputSchema["required"]), required)

            missing_coverage = await session.call_tool(
                "adjudicate_execution_coverage",
                {
                    "task_id": "mcp-missing-coverage",
                    "coverage_epoch_id": "coverage_epoch_invalid",
                },
            )
            self.assertTrue(missing_coverage.isError)
            self.assertNotIn(
                str(PROJECT_ROOT),
                " ".join(item.text for item in missing_coverage.content if hasattr(item, "text")),
            )

            missing_e2p = await session.call_tool(
                "capture_research_task_report_writing_inputs",
                {
                    "task_id": "mcp-missing-e2p",
                    "coverage_matrix_id": "coverage_matrix_invalid",
                },
            )
            self.assertTrue(missing_e2p.isError)
            self.assertNotIn(
                str(PROJECT_ROOT),
                " ".join(item.text for item in missing_e2p.content if hasattr(item, "text")),
            )

            e2p_missing_calls = (
                (
                    "submit_research_task_report_proposal",
                    {
                        "task_id": "mcp-missing-e2p",
                        "report_writing_packet_id": "report_writing_packet_invalid",
                        "proposer_id": "writer-a",
                        "report": {},
                    },
                ),
                (
                    "finalize_research_task_report_review",
                    {
                        "task_id": "mcp-missing-e2p",
                        "workflow_id": "research_task_report_workflow_invalid",
                        "scientific_review": {},
                    },
                ),
                (
                    "confirm_research_task_report_decision",
                    {
                        "task_id": "mcp-missing-e2p",
                        "workflow_id": "research_task_report_workflow_invalid",
                        "researcher_decision": {},
                    },
                ),
            )
            for tool_name, arguments in e2p_missing_calls:
                with self.subTest(tool=tool_name):
                    missing = await session.call_tool(tool_name, arguments)
                    self.assertTrue(missing.isError)
                    self.assertNotIn(
                        str(PROJECT_ROOT),
                        " ".join(item.text for item in missing.content if hasattr(item, "text")),
                    )

            result = await session.call_tool(
                "dispatch_research_input",
                {"text": "系统研究 TP53 在前列腺癌中的作用。"},
            )
            self.assertFalse(result.isError)
            self.assertIsNotNone(result.structuredContent)
            self.assertEqual(result.structuredContent["status"], "ROUTED")
            self.assertEqual(
                result.structuredContent["route"],
                "SCIENTIFIC_DECOMPOSITION",
            )


if __name__ == "__main__":
    unittest.main()
