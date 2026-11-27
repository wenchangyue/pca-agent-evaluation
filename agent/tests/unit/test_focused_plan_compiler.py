from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import jsonschema

from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.planning import focus as focus_module
from pca_research_agent.planning.focus import (
    FocusCapabilitySelection,
    FocusClassGapReason,
    FocusCoverageState,
    FocusDependencyDisposition,
    FocusedPlanCompiler,
    FocusedPlanError,
    FocusedPlanReviewer,
    FocusNodeDisposition,
    focused_plan_runtime_blocking_execution_constraints,
    focused_plan_runtime_eligible_selections,
)
from pca_research_agent.planning.focus_store import FocusedPlanEntryStore
from pca_research_agent.planning.models import PlanStatus
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.review.service import ScientificReviewer
from tests.fixtures.non_recipe_registry import non_recipe_registries
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _ApprovingReviewClient:
    def __init__(self, *, summary: str) -> None:
        self.summary = summary
        self.last_payload = None

    def review_question_graph(self, payload):
        self.last_payload = payload
        graph = payload["research_question_graph"]
        return {
            "overall_recommendation": "APPROVE",
            "dimension_results": [
                {
                    "dimension": dimension,
                    "verdict": "PASS",
                    "rationale": f"{dimension} passes for this reviewed scope.",
                    "affected_node_ids": [],
                }
                for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
            ],
            "node_reviews": [
                {
                    "node_id": node["node_id"],
                    "verdict": "KEEP",
                    "rationale": "The node is proportionate to the stated scope.",
                    "revised_question": None,
                }
                for node in graph["nodes"]
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": [],
            "revision_instructions": [],
            "summary": self.summary,
        }


def _source(raw_text: str):
    request = DispatchRequest(raw_text=raw_text)
    graph = ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )
    review = ScientificReviewer(
        _ApprovingReviewClient(summary="The full source graph is approved.")
    ).review(graph)
    return graph, review


def _persist_source(root: Path, *, task_id: str, graph, review):
    return TaskDecompositionBundleStore(root).persist(
        task_id=task_id,
        intent=graph.intent,
        question_graph=graph,
        scientific_review=review,
        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
    )


def _survival_node(graph):
    return next(
        node
        for node in graph.nodes
        if node.node_id == "single_gene_or_protein__clinical_association"
    )


def _candidate_fixture(root: Path, *, task_id: str):
    graph, source_review = _source(
        "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
    )
    bundle = _persist_source(
        root,
        task_id=task_id,
        graph=graph,
        review=source_review,
    )
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    compiler = FocusedPlanCompiler(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )
    candidate = compiler.propose(
        task_id=task_id,
        decomposition_bundle_id=bundle.decomposition_bundle_id,
        source_graph=graph,
        source_review=source_review,
        selections=(
            FocusCapabilitySelection(
                node_id=_survival_node(graph).node_id,
                capability_id="pca.survival.tp53_pfs",
                version="0.1.0",
                focus_reason="One registered validation slice.",
            ),
        ),
        proposed_by="planner-agent",
        proposal_reason="Adversarial integrity fixture.",
    )
    receipt = FocusedPlanReviewer(
        _ApprovingReviewClient(summary="The focused graph is approved.")
    ).review(candidate)
    return compiler, candidate, receipt


def _focus_host_binding(
    *,
    task_id: str,
    intent_event_id: str = "control_event_1111111111111111",
    action_key_sha256: str = "a" * 64,
) -> dict[str, object]:
    return {
        "schema_version": "0.1.0",
        "source_type": "CODEX_HOST_HANDOFF",
        "task_id": task_id,
        "action_type": "FOCUS_SELECT",
        "source_action_intent_event_id": intent_event_id,
        "expected_action_key_sha256": action_key_sha256,
        "child_attempt_label": f"m4e-focus-select-{action_key_sha256[:16]}",
        "model_action_request_id": "model_action_request_2222222222222222",
        "model_action_request_artifact": {
            "artifact_type": "research_task_model_action_request",
            "relative_path": (
                f"{task_id}/model_actions/requests/"
                "model_action_request_2222222222222222.json"
            ),
            "sha256": "b" * 64,
            "byte_size": 123,
            "media_type": "application/json",
        },
    }


def _finalize(compiler, *, candidate, receipt):
    return compiler.finalize(
        candidate=candidate,
        review_receipt=receipt,
        researcher_id="researcher-yue",
        decision_reason="Approve the explicitly limited execution.",
        reviewed_all_node_exclusions=True,
        reviewed_all_capability_class_gaps=True,
        reviewed_all_dependency_omissions=True,
        confirms_full_scope_claim_false=True,
        confirms_omitted_scope_remains_uncompleted=True,
        approved_experimental_capabilities=(),
    )


class FocusedPlanCompilerTests(unittest.TestCase):
    def test_host_source_binding_enters_candidate_review_and_store_identity(
        self,
    ) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        task_id = "focused-host-binding"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            capability_registry, workflow_registry = (
                synthetic_analysis_registries(root)
            )
            compiler = FocusedPlanCompiler(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            options = {
                "task_id": task_id,
                "decomposition_bundle_id": bundle.decomposition_bundle_id,
                "source_graph": graph,
                "source_review": source_review,
                "selections": (
                    FocusCapabilitySelection(
                        node_id=_survival_node(graph).node_id,
                        capability_id="pca.survival.tp53_pfs",
                        version="0.1.0",
                        focus_reason="One registered validation slice.",
                    ),
                ),
                "proposed_by": "planner-agent",
                "proposal_reason": "Host attribution fixture.",
            }
            legacy = compiler.propose(**options)
            binding = _focus_host_binding(task_id=task_id)
            host = compiler.propose(
                **options,
                host_model_action_source_binding=binding,
            )
            second = compiler.propose(
                **options,
                host_model_action_source_binding=_focus_host_binding(
                    task_id=task_id,
                    intent_event_id="control_event_3333333333333333",
                ),
            )

            self.assertEqual(host.schema_version, "1.2.0")
            self.assertEqual(host.host_model_action_source_binding, binding)
            self.assertNotEqual(
                host.focused_plan_candidate_id,
                legacy.focused_plan_candidate_id,
            )
            self.assertNotEqual(
                host.focused_plan_candidate_id,
                second.focused_plan_candidate_id,
            )
            self.assertEqual(
                compiler.rebuild_candidate(host.to_dict()).to_dict(),
                host.to_dict(),
            )

            receipt = FocusedPlanReviewer(
                _ApprovingReviewClient(summary="The Host focus is approved.")
            ).review(host)
            self.assertEqual(receipt.schema_version, "1.2.0")
            self.assertEqual(
                receipt.host_model_action_source_binding,
                binding,
            )
            compiler.verify_review_receipt(
                candidate=host,
                review_receipt=receipt,
            )

            entry_store = FocusedPlanEntryStore(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            candidate_bundle = entry_store.persist_candidate(host)
            review_bundle = entry_store.persist_review(
                candidate=host,
                review_receipt=receipt,
            )
            self.assertEqual(
                candidate_bundle.candidate.host_model_action_source_binding,
                binding,
            )
            self.assertEqual(
                review_bundle.review_receipt.host_model_action_source_binding,
                binding,
            )

    def test_host_source_binding_cannot_be_combined_with_provider_receipt(
        self,
    ) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        task_id = "focused-host-provider-conflict"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            capability_registry, workflow_registry = (
                synthetic_analysis_registries(root)
            )
            compiler = FocusedPlanCompiler(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "cannot bind a Provider call receipt",
            ):
                compiler.propose(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    source_graph=graph,
                    source_review=source_review,
                    selections=(
                        FocusCapabilitySelection(
                            node_id=_survival_node(graph).node_id,
                            capability_id="pca.survival.tp53_pfs",
                            version="0.1.0",
                            focus_reason="One registered validation slice.",
                        ),
                    ),
                    proposed_by="planner-agent",
                    proposal_reason="Invalid mixed provenance.",
                    proposal_provider_call_id="provider_call_invalid_mix",
                    host_model_action_source_binding=_focus_host_binding(
                        task_id=task_id
                    ),
                )

    def test_pre_audit_restriction_blocks_runtime_selection_and_direct_proposal(
        self,
    ) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系；数据审计项目发布正式 "
            "release 前不要下载或分析数据。"
        )
        retrieval = CapabilityRetriever().retrieve(graph, source_review)
        self.assertEqual(
            focused_plan_runtime_eligible_selections(
                retrieval,
                research_intent=graph.intent,
            ),
            (),
        )
        self.assertEqual(
            focused_plan_runtime_blocking_execution_constraints(
                retrieval,
                graph.intent,
                question_node_ids={
                    "single_gene_or_protein__identity_cross_species"
                },
            ),
            (),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-pre-audit-restricted"
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "blocked by ResearchIntent execution constraints",
            ):
                FocusedPlanCompiler(root).propose(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    source_graph=graph,
                    source_review=source_review,
                    selections=(
                        FocusCapabilitySelection(
                            node_id=_survival_node(graph).node_id,
                            capability_id="pca.survival.tp53_pfs",
                            version="0.1.0",
                            focus_reason="Attempt a prohibited public-data analysis.",
                        ),
                    ),
                    proposed_by="planner-agent",
                    proposal_reason="Adversarial pre-audit execution attempt.",
                )

    def test_decomposition_store_rejects_removed_execution_restrictions(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系；数据审计项目发布正式 "
            "release 前不要下载或分析数据。"
        )
        forged_intent = replace(graph.intent, constraints=())
        forged_graph = replace(graph, intent=forged_intent)
        with tempfile.TemporaryDirectory() as temp_dir, self.assertRaisesRegex(
            TaskDecompositionBundleStoreError,
            "omitted explicit execution constraints",
        ):
            TaskDecompositionBundleStore(Path(temp_dir)).persist(
                task_id="focused-forged-execution-constraint",
                intent=forged_intent,
                question_graph=forged_graph,
                scientific_review=source_review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )

    def test_legacy_v1_review_packet_remains_loadable_after_rule_upgrade(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            compiler, candidate, receipt = _candidate_fixture(
                root,
                task_id="focused-legacy-review-packet",
            )
            legacy_request = {
                **ScientificReviewer().build_model_request(candidate.focused_graph),
                "focus_provenance": candidate.review_context(),
            }
            legacy_receipt = replace(
                receipt,
                focused_plan_review_receipt_id="",
                review_packet_sha256=focus_module._sha256(legacy_request),
            )
            legacy_receipt = replace(
                legacy_receipt,
                focused_plan_review_receipt_id=focus_module._content_id(
                    "focused_review",
                    legacy_receipt.to_dict(),
                    blank_field="focused_plan_review_receipt_id",
                ),
            )

            self.assertEqual(
                compiler.verify_review_receipt(
                    candidate=candidate,
                    review_receipt=legacy_receipt,
                ),
                legacy_receipt,
            )
            capability_registry, workflow_registry = synthetic_analysis_registries(
                root
            )
            store = FocusedPlanEntryStore(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            store.persist_candidate(candidate)
            persisted = store.persist_review(
                candidate=candidate,
                review_receipt=legacy_receipt,
            )
            self.assertEqual(
                store.load_review(
                    task_id=candidate.task_id,
                    focused_plan_candidate_id=candidate.focused_plan_candidate_id,
                    focused_plan_review_receipt_id=(
                        legacy_receipt.focused_plan_review_receipt_id
                    ),
                ),
                persisted,
            )

    def test_real_registry_recipes_preserve_tp53_focus_and_explain_genomic_gap(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            _, candidate, _ = _candidate_fixture(
                Path(temp_dir), task_id="focused-tp53-with-recipes"
            )
            self.assertEqual(
                tuple((item.capability_id, item.version) for item in candidate.selections),
                (("pca.survival.tp53_pfs", "0.1.0"),),
            )
            self.assertFalse(candidate.can_build_plan)
            genomic_gaps = [
                gap for gap in candidate.class_gaps
                if gap.capability_class == "genomic_analysis"
            ]
            self.assertTrue(genomic_gaps)
            for gap in genomic_gaps:
                self.assertEqual(
                    gap.reason_code, FocusClassGapReason.APPLICABLE_NOT_SELECTED
                )
                self.assertIn(
                    "pca.recipe.genomic_association@0.1.0",
                    gap.candidate_capability_versions,
                )

    def test_natural_tp53_focus_preserves_all_omissions_and_builds_ready_plan(
        self,
    ) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        node = _survival_node(graph)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-tp53-pfs"
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            capability_registry, workflow_registry = synthetic_analysis_registries(
                root
            )
            capability_registry, workflow_registry = non_recipe_registries(
                root, capability_registry
            )
            compiler = FocusedPlanCompiler(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
                now=lambda: datetime(2026, 8, 4, 20, 0, tzinfo=UTC),
            )
            selection = FocusCapabilitySelection(
                node_id=node.node_id,
                capability_id="pca.survival.tp53_pfs",
                version="0.1.0",
                focus_reason=(
                    "Run the registered TP53-PFS slice while preserving the broader "
                    "research scope as explicit gaps."
                ),
            )
            candidate = compiler.propose(
                task_id=task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                source_graph=graph,
                source_review=source_review,
                selections=(selection,),
                proposed_by="planner-agent",
                proposal_reason="Create one executable validation slice.",
            )
            repeated = compiler.propose(
                task_id=task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                source_graph=graph,
                source_review=source_review,
                selections=(selection,),
                proposed_by="planner-agent",
                proposal_reason="Create one executable validation slice.",
            )
            self.assertEqual(
                candidate.focused_plan_candidate_id,
                repeated.focused_plan_candidate_id,
            )
            self.assertFalse(candidate.full_scope_claim)
            self.assertTrue(candidate.omitted_scope_must_remain_visible)
            self.assertFalse(candidate.can_build_plan)
            self.assertEqual(len(candidate.focused_graph.nodes), 1)
            self.assertEqual(
                candidate.focused_graph.nodes[0].candidate_capability_classes,
                ("survival_analysis",),
            )
            self.assertFalse(candidate.focused_graph.nodes[0].dependencies)
            self.assertEqual(
                candidate.coverage_budget.source_question_node_count,
                len(graph.nodes),
            )
            self.assertEqual(candidate.coverage_budget.included_question_node_count, 1)
            self.assertEqual(len(candidate.node_partitions), len(graph.nodes))
            self.assertEqual(
                sum(
                    item.disposition is FocusNodeDisposition.INCLUDED
                    for item in candidate.node_partitions
                ),
                1,
            )
            self.assertEqual(
                candidate.coverage_budget.source_capability_class_count,
                candidate.coverage_budget.selected_capability_class_count
                + len(candidate.class_gaps),
            )
            self.assertTrue(
                any(
                    item.reason_code
                    is FocusClassGapReason.NO_REGISTERED_IMPLEMENTATION
                    for item in candidate.class_gaps
                )
            )
            self.assertTrue(
                any(
                    item.reason_code
                    is FocusClassGapReason.REGISTERED_BUT_INAPPLICABLE
                    for item in candidate.class_gaps
                )
            )
            self.assertTrue(
                any(
                    item.disposition is FocusDependencyDisposition.OMITTED
                    for item in candidate.dependency_partitions
                )
            )

            focus_review_client = _ApprovingReviewClient(
                summary="The limited executable focus is scientifically honest."
            )
            receipt = FocusedPlanReviewer(focus_review_client).review(candidate)
            self.assertIn("focus_provenance", focus_review_client.last_payload)
            self.assertEqual(
                len(
                    focus_review_client.last_payload["focus_provenance"][
                        "node_partitions"
                    ]
                ),
                len(graph.nodes),
            )
            self.assertNotEqual(
                receipt.scientific_review.review_id,
                source_review.review_id,
            )
            result = compiler.finalize(
                candidate=candidate,
                review_receipt=receipt,
                researcher_id="researcher-yue",
                decision_reason=(
                    "Approve this partial execution without treating it as full scope."
                ),
                reviewed_all_node_exclusions=True,
                reviewed_all_capability_class_gaps=True,
                reviewed_all_dependency_omissions=True,
                confirms_full_scope_claim_false=True,
                confirms_omitted_scope_remains_uncompleted=True,
                approved_experimental_capabilities=(
                    "pca.survival.tp53_pfs@0.1.0",
                ),
            )
            self.assertEqual(result.plan.status, PlanStatus.READY)
            self.assertTrue(result.plan.can_execute)
            self.assertEqual(
                result.researcher_decision.approved_experimental_capabilities,
                ("pca.survival.tp53_pfs@0.1.0",),
            )
            self.assertEqual(len(result.plan.nodes), 1)
            self.assertEqual(
                result.plan.nodes[0].capability_id,
                "pca.survival.tp53_pfs",
            )
            self.assertFalse(result.manifest.full_scope_claim)
            self.assertTrue(result.manifest.omitted_scope_must_remain_visible)
            self.assertEqual(len(result.manifest.e2n_scope_seed), len(graph.nodes))
            self.assertTrue(
                all(
                    item.priority == "REQUIRED"
                    and item.delivery_scope_disposition
                    is FocusNodeDisposition.INCLUDED
                    for item in result.manifest.e2n_scope_seed
                )
            )
            self.assertEqual(
                sum(
                    item.execution_focus_disposition
                    is FocusNodeDisposition.EXCLUDED
                    and item.coverage_state is FocusCoverageState.UNCOVERED
                    for item in result.manifest.e2n_scope_seed
                ),
                len(graph.nodes) - 1,
            )
            included_seed = next(
                item
                for item in result.manifest.e2n_scope_seed
                if item.execution_focus_disposition
                is FocusNodeDisposition.INCLUDED
            )
            self.assertEqual(
                included_seed.coverage_state,
                FocusCoverageState.COVERED_BY_FOCUS,
            )
            self.assertEqual(
                included_seed.included_capability_classes,
                ("survival_analysis",),
            )
            self.assertIn(
                "biomarker_analysis",
                included_seed.excluded_capability_classes,
            )

            ResearchPlanStore(root).persist(result.plan)
            self.assertEqual(
                ResearchPlanStore(root).load(
                    task_id=task_id,
                    plan_id=result.plan.plan_id,
                ),
                result.plan,
            )
            for payload, schema_name in (
                (candidate.to_dict(), "focused_plan_candidate.schema.json"),
                (receipt.to_dict(), "focused_plan_review_receipt.schema.json"),
                (
                    result.researcher_decision.to_dict(),
                    "focused_plan_researcher_decision.schema.json",
                ),
                (
                    result.manifest.to_dict(),
                    "focused_plan_compilation_manifest.schema.json",
                ),
            ):
                schema = json.loads(
                    (PROJECT_ROOT / "schemas" / schema_name).read_text(
                        encoding="utf-8"
                    )
                )
                jsonschema.validate(payload, schema)

    def test_brca2_focus_cannot_select_tp53_pfs(self) -> None:
        graph, source_review = _source(
            "系统研究 BRCA2 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-brca2-pfs"
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "not an exact applicable retrieval candidate",
            ):
                FocusedPlanCompiler(root).propose(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    source_graph=graph,
                    source_review=source_review,
                    selections=(
                        FocusCapabilitySelection(
                            node_id=_survival_node(graph).node_id,
                            capability_id="pca.survival.tp53_pfs",
                            version="0.1.0",
                            focus_reason="Invalid cross-gene selection.",
                        ),
                    ),
                    proposed_by="planner-agent",
                    proposal_reason="Adversarial selection test.",
                )

    def test_non_analysis_runtime_capability_cannot_enter_focused_v0_1(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        evidence_node = next(
            node
            for node in graph.nodes
            if node.node_id == "single_gene_or_protein__evidence_landscape"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-pubmed-runtime-gap"
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "only permits exact capabilities registered",
            ):
                FocusedPlanCompiler(root).propose(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    source_graph=graph,
                    source_review=source_review,
                    selections=(
                        FocusCapabilitySelection(
                            node_id=evidence_node.node_id,
                            capability_id="pca.evidence.pubmed_search",
                            version="0.2.0",
                            focus_reason="Try to execute a non-analysis capability.",
                        ),
                    ),
                    proposed_by="planner-agent",
                    proposal_reason="Runtime registration boundary test.",
                )

    def test_source_graph_drift_from_bundle_fails_closed(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-source-drift"
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "do not match the immutable decomposition bundle",
            ):
                FocusedPlanCompiler(root).propose(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    source_graph=replace(graph, graph_id="rqg_0000000000000000"),
                    source_review=source_review,
                    selections=(
                        FocusCapabilitySelection(
                            node_id=_survival_node(graph).node_id,
                            capability_id="pca.survival.tp53_pfs",
                            version="0.1.0",
                            focus_reason="Invalid drift test.",
                        ),
                    ),
                    proposed_by="planner-agent",
                    proposal_reason="Source integrity test.",
                )

    def test_researcher_must_confirm_every_omission_before_ready_plan(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-missing-attestation"
            bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            capability_registry, workflow_registry = synthetic_analysis_registries(
                root
            )
            compiler = FocusedPlanCompiler(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            candidate = compiler.propose(
                task_id=task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                source_graph=graph,
                source_review=source_review,
                selections=(
                    FocusCapabilitySelection(
                        node_id=_survival_node(graph).node_id,
                        capability_id="pca.survival.tp53_pfs",
                        version="0.1.0",
                        focus_reason="One registered validation slice.",
                    ),
                ),
                proposed_by="planner-agent",
                proposal_reason="Attestation boundary test.",
            )
            receipt = FocusedPlanReviewer(
                _ApprovingReviewClient(summary="The focused graph is approved.")
            ).review(candidate)
            with self.assertRaisesRegex(
                FocusedPlanError,
                "Every focused-execution attestation must be true",
            ):
                compiler.finalize(
                    candidate=candidate,
                    review_receipt=receipt,
                    researcher_id="researcher-yue",
                    decision_reason="Incomplete attestation test.",
                    reviewed_all_node_exclusions=True,
                    reviewed_all_capability_class_gaps=True,
                    reviewed_all_dependency_omissions=False,
                    confirms_full_scope_claim_false=True,
                    confirms_omitted_scope_remains_uncompleted=True,
                    approved_experimental_capabilities=(),
                )

    def test_experimental_capability_requires_exact_explicit_approval(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            compiler, candidate, receipt = _candidate_fixture(
                Path(temp_dir),
                task_id="focused-experimental-approval",
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "Experimental Capability approvals must exactly match",
            ):
                _finalize(
                    compiler,
                    candidate=candidate,
                    receipt=receipt,
                )

    def test_recomputed_candidate_id_cannot_hide_focused_graph_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            compiler, candidate, _ = _candidate_fixture(
                Path(temp_dir),
                task_id="focused-forged-graph",
            )
            forged_graph = replace(
                candidate.focused_graph,
                nodes=(
                    replace(
                        candidate.focused_graph.nodes[0],
                        question="Forged broader claim not present in the source graph.",
                    ),
                ),
            )
            forged = replace(
                candidate,
                focused_plan_candidate_id="",
                focused_graph=forged_graph,
            )
            forged = replace(
                forged,
                focused_plan_candidate_id=focus_module._content_id(
                    "focused_candidate",
                    forged.to_dict(),
                    blank_field="focused_plan_candidate_id",
                ),
            )
            forged_receipt = FocusedPlanReviewer(
                _ApprovingReviewClient(summary="The forged graph is approved.")
            ).review(forged)
            with self.assertRaisesRegex(
                FocusedPlanError,
                "differs from the immutable source projection",
            ):
                _finalize(
                    compiler,
                    candidate=forged,
                    receipt=forged_receipt,
                )

    def test_recomputed_ids_cannot_forge_class_gap_as_unregistered(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            compiler, candidate, _ = _candidate_fixture(
                Path(temp_dir),
                task_id="focused-forged-class-gap",
            )
            target = next(
                item
                for item in candidate.class_gaps
                if item.reason_code is FocusClassGapReason.APPLICABLE_NOT_SELECTED
            )
            forged_gaps = tuple(
                replace(
                    item,
                    reason_code=FocusClassGapReason.NO_REGISTERED_IMPLEMENTATION,
                    candidate_capability_versions=(),
                    rejected_capability_versions=(),
                )
                if item == target
                else item
                for item in candidate.class_gaps
            )
            forged = replace(
                candidate,
                focused_plan_candidate_id="",
                class_gaps=forged_gaps,
            )
            forged = replace(
                forged,
                focused_graph=replace(
                    forged.focused_graph,
                    graph_id=focus_module._focused_graph_id_from_candidate(forged),
                ),
            )
            forged = replace(
                forged,
                focused_plan_candidate_id=focus_module._content_id(
                    "focused_candidate",
                    forged.to_dict(),
                    blank_field="focused_plan_candidate_id",
                ),
            )
            forged_receipt = FocusedPlanReviewer(
                _ApprovingReviewClient(summary="The forged gap packet is approved.")
            ).review(forged)
            with self.assertRaisesRegex(
                FocusedPlanError,
                "class gaps differ from current source retrieval",
            ):
                _finalize(
                    compiler,
                    candidate=forged,
                    receipt=forged_receipt,
                )

    def test_researcher_identity_comparison_is_case_insensitive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            compiler, candidate, receipt = _candidate_fixture(
                Path(temp_dir),
                task_id="focused-role-casefold",
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "proposal author cannot approve",
            ):
                compiler.finalize(
                    candidate=candidate,
                    review_receipt=receipt,
                    researcher_id="Planner-Agent",
                    decision_reason="Attempt a case-only identity bypass.",
                    reviewed_all_node_exclusions=True,
                    reviewed_all_capability_class_gaps=True,
                    reviewed_all_dependency_omissions=True,
                    confirms_full_scope_claim_false=True,
                    confirms_omitted_scope_remains_uncompleted=True,
                    approved_experimental_capabilities=(
                        "pca.survival.tp53_pfs@0.1.0",
                    ),
                )

    def test_nested_focused_payloads_cannot_be_empty_objects(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            _, candidate, receipt = _candidate_fixture(
                Path(temp_dir),
                task_id="focused-nested-schema",
            )
            candidate_payload = candidate.to_dict()
            candidate_payload["focused_graph"] = {}
            candidate_schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "focused_plan_candidate.schema.json"
                ).read_text(encoding="utf-8")
            )
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(candidate_payload, candidate_schema)

            receipt_payload = receipt.to_dict()
            receipt_payload["scientific_review"] = {}
            receipt_schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "focused_plan_review_receipt.schema.json"
                ).read_text(encoding="utf-8")
            )
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(receipt_payload, receipt_schema)

    def test_identity_json_rejects_unknown_python_types(self) -> None:
        with self.assertRaises(TypeError):
            focus_module._json_value({"unsupported": object()})

    def test_recomputed_review_receipt_id_cannot_change_review_packet_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            compiler, candidate, receipt = _candidate_fixture(
                Path(temp_dir),
                task_id="focused-forged-review-packet",
            )
            forged_receipt = replace(
                receipt,
                focused_plan_review_receipt_id="",
                review_packet_sha256="0" * 64,
            )
            forged_receipt = replace(
                forged_receipt,
                focused_plan_review_receipt_id=focus_module._content_id(
                    "focused_review",
                    forged_receipt.to_dict(),
                    blank_field="focused_plan_review_receipt_id",
                ),
            )
            with self.assertRaisesRegex(
                FocusedPlanError,
                "did not bind the current omission packet",
            ):
                _finalize(
                    compiler,
                    candidate=candidate,
                    receipt=forged_receipt,
                )


if __name__ == "__main__":
    unittest.main()
