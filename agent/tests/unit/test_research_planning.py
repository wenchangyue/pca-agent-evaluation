from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import jsonschema

from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.planning.builder import (
    CapabilitySelection,
    ResearchPlanBuilder,
    ResearchPlanError,
)
from pca_research_agent.planning.models import PlanStatus
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.review.service import ScientificReviewer

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _ReviewClient:
    def review_question_graph(self, payload: object) -> dict[str, object]:
        graph = payload["research_question_graph"]
        return {
            "overall_recommendation": "APPROVE",
            "dimension_results": [
                {
                    "dimension": dimension,
                    "verdict": "PASS",
                    "rationale": f"{dimension} is adequate.",
                    "affected_node_ids": [],
                }
                for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
            ],
            "node_reviews": [
                {
                    "node_id": node["node_id"],
                    "verdict": "KEEP",
                    "rationale": "The focused node is relevant.",
                    "revised_question": None,
                }
                for node in graph["nodes"]
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": [],
            "revision_instructions": [],
            "summary": "The focused graph may enter capability retrieval.",
        }


def _focused_survival_graph():
    request = DispatchRequest(
        raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。"
    )
    graph = ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )
    source = next(
        node
        for node in graph.nodes
        if "survival_analysis" in node.candidate_capability_classes
    )
    node = replace(
        source,
        candidate_capability_classes=("survival_analysis",),
        dependencies=(),
        question=(
            "In TCGA-PRAD PanCancer Atlas, is protein-altering TP53 mutation "
            "status associated with cBioPortal progression-free survival?"
        ),
    )
    return replace(graph, nodes=(node,), edges=())


def _focused_evidence_graph():
    request = DispatchRequest(
        raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。"
    )
    graph = ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )
    source = next(
        node
        for node in graph.nodes
        if "evidence_search" in node.candidate_capability_classes
    )
    node = replace(
        source,
        candidate_capability_classes=("evidence_search",),
        dependencies=(),
        question=(
            "Which PubMed records evaluate TP53 status and progression "
            "endpoints in human prostate cancer?"
        ),
    )
    return replace(graph, nodes=(node,), edges=())


class ResearchPlanningTests(unittest.TestCase):
    def test_public_data_restriction_blocks_direct_plan_builder_bypass(self) -> None:
        graph = _focused_survival_graph()
        review = ScientificReviewer(_ReviewClient()).review(graph)
        selection = CapabilitySelection(
            node_id=graph.nodes[0].node_id,
            capability_id="pca.survival.tp53_pfs",
            version="0.1.0",
        )

        with self.assertRaisesRegex(
            ResearchPlanError,
            "DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS",
        ):
            ResearchPlanBuilder().build(
                task_id="plain-public-data-planning-test",
                graph=graph,
                review=review,
                selections=(selection,),
                experimental_approvals=("pca.survival.tp53_pfs@0.1.0",),
            )

    def test_recipe_defers_passport_but_preserves_researcher_prohibition(self) -> None:
        graph = _focused_survival_graph()
        selection = CapabilitySelection(
            node_id=graph.nodes[0].node_id,
            capability_id="pca.recipe.survival_cox", version="0.1.0",
        )
        for prohibited in (False, True):
            with self.subTest(prohibited=prohibited):
                constraints = (
                    "DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD",
                    "DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS",
                ) + (("DATA_ANALYSIS_PROHIBITED",) if prohibited else ())
                source = replace(graph, intent=replace(graph.intent, constraints=constraints))
                review = ScientificReviewer(_ReviewClient()).review(source)
                args = {
                    "task_id": "recipe-planning-test", "graph": source, "review": review,
                    "selections": (selection,),
                    "experimental_approvals": ("pca.recipe.survival_cox@0.1.0",),
                }
                if prohibited:
                    with self.assertRaisesRegex(ResearchPlanError, "DATA_ANALYSIS_PROHIBITED"):
                        ResearchPlanBuilder().build(**args)
                else:
                    plan = ResearchPlanBuilder().build(**args)
                    self.assertEqual(plan.status, PlanStatus.READY)
                    self.assertEqual(plan.nodes[0].status.value, "READY")

    def test_experimental_capability_requires_explicit_approval(self) -> None:
        graph = _focused_evidence_graph()
        review = ScientificReviewer(_ReviewClient()).review(graph)
        selection = CapabilitySelection(
            node_id=graph.nodes[0].node_id,
            capability_id="pca.evidence.pubmed_search",
            version="0.2.0",
        )
        blocked = ResearchPlanBuilder().build(
            task_id="planning-test",
            graph=graph,
            review=review,
            selections=(selection,),
        )
        self.assertEqual(blocked.status, PlanStatus.BLOCKED)
        self.assertFalse(blocked.can_execute)
        self.assertEqual(blocked.next_stage, "CAPABILITY_APPROVAL")

        ready = ResearchPlanBuilder().build(
            task_id="planning-test",
            graph=graph,
            review=review,
            selections=(selection,),
            experimental_approvals=("pca.evidence.pubmed_search@0.2.0",),
        )
        self.assertEqual(ready.status, PlanStatus.READY)
        self.assertTrue(ready.can_execute)
        self.assertEqual(
            ready.nodes[0].capability_id,
            "pca.evidence.pubmed_search",
        )

    def test_plan_matches_json_schema_and_round_trips_immutably(self) -> None:
        graph = _focused_evidence_graph()
        review = ScientificReviewer(_ReviewClient()).review(graph)
        plan = ResearchPlanBuilder().build(
            task_id="planning-roundtrip",
            graph=graph,
            review=review,
            selections=(
                CapabilitySelection(
                    node_id=graph.nodes[0].node_id,
                    capability_id="pca.evidence.pubmed_search",
                    version="0.2.0",
                ),
            ),
            experimental_approvals=("pca.evidence.pubmed_search@0.2.0",),
        )
        schema = json.loads(
            (
                PROJECT_ROOT / "schemas" / "research_plan_graph.schema.json"
            ).read_text(encoding="utf-8")
        )
        jsonschema.validate(plan.to_dict(), schema)
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchPlanStore(Path(temp_dir))
            store.persist(plan)
            loaded = store.load(task_id=plan.task_id, plan_id=plan.plan_id)
            self.assertEqual(loaded, plan)
            with self.assertRaisesRegex(
                ResearchPlanStoreError,
                "already exists",
            ):
                store.persist(plan)

    def test_plan_store_detects_tampering(self) -> None:
        graph = _focused_evidence_graph()
        review = ScientificReviewer(_ReviewClient()).review(graph)
        plan = ResearchPlanBuilder().build(
            task_id="planning-tamper",
            graph=graph,
            review=review,
            selections=(
                CapabilitySelection(
                    node_id=graph.nodes[0].node_id,
                    capability_id="pca.evidence.pubmed_search",
                    version="0.2.0",
                ),
            ),
            experimental_approvals=("pca.evidence.pubmed_search@0.2.0",),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ResearchPlanStore(root).persist(plan)
            path = (
                root
                / plan.task_id
                / "plans"
                / plan.plan_id
                / "research_plan_graph.json"
            )
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ResearchPlanStoreError,
                "integrity check",
            ):
                ResearchPlanStore(root).load(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                )


if __name__ == "__main__":
    unittest.main()
