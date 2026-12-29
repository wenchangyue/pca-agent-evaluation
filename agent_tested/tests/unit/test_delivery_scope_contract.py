from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jsonschema

from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.planning.builder import CapabilitySelection, ResearchPlanBuilder
from pca_research_agent.planning.models import derive_revision_plan_id
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.review.service import ScientificReviewer
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
    DeliveryScopeContractError,
)
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXED_NOW = datetime(2026, 8, 3, 12, 0, tzinfo=UTC)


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
                    "rationale": "The focused question is required.",
                    "revised_question": None,
                }
                for node in graph["nodes"]
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": [],
            "revision_instructions": [],
            "summary": "The graph may enter capability retrieval.",
        }


def _sources():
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
    focused = replace(graph, nodes=(node,), edges=())
    review = ScientificReviewer(_ReviewClient()).review(focused)
    return focused.intent, focused, review


def _two_node_sources():
    intent, graph, _ = _sources()
    source = graph.nodes[0]
    replication = replace(
        source,
        node_id=f"{source.node_id}__replication",
        question=(
            "Does an independent prostate cancer cohort replicate the association "
            "between TP53 status and PFS?"
        ),
    )
    expanded = replace(graph, nodes=(source, replication), edges=())
    review = ScientificReviewer(_ReviewClient()).review(expanded)
    return intent, expanded, review


def _persist_sources_and_plan(root: Path, task_id: str):
    intent, graph, review = _sources()
    bundle = TaskDecompositionBundleStore(root).persist(
        task_id=task_id,
        intent=intent,
        question_graph=graph,
        scientific_review=review,
        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
    )
    capability_registry, _ = synthetic_analysis_registries(root)
    plan = ResearchPlanBuilder(capability_registry).build(
        task_id=task_id,
        graph=graph,
        review=review,
        selections=(
            CapabilitySelection(
                node_id=graph.nodes[0].node_id,
                capability_id="pca.survival.tp53_pfs",
                version="0.1.0",
            ),
        ),
        experimental_approvals=("pca.survival.tp53_pfs@0.1.0",),
    )
    ResearchPlanStore(root).persist(plan)
    return bundle, graph, plan


def _proposal(graph, plan, *, root_reason: str | None = None) -> dict[str, object]:
    node_id = graph.nodes[0].node_id
    return {
        "schema_version": "1.0.0",
        "root_plan_id": plan.plan_id,
        "root_plan_selection_reason": root_reason,
        "proposed_by": "delivery-scope-proposer",
        "proposal_reason": "Bind the approved survival question before execution.",
        "scope_items": [
            {
                "question_node_id": node_id,
                "priority": "REQUIRED",
                "disposition": "INCLUDED",
                "inclusion_or_exclusion_reason": "",
                "required_delivery_keys": ["survival_result"],
                "expected_record_bindings": [
                    {
                        "claim_record_type": "ANALYSIS_RESULT",
                        "producer_type": "WORK_NODE_COMPLETION",
                        "question_node_id": node_id,
                        "required_min_count": 1,
                        "join_fields": [
                            "source_analysis_id",
                            "work_node_completion.analysis_id",
                        ],
                    }
                ],
                "researcher_confirmation_required": False,
            }
        ],
        "delivery_items": [
            {
                "delivery_key": "survival_result",
                "delivery_type": "ANALYSIS_RESULT_SET",
                "description": "Reviewed TP53 progression-free survival result.",
                "required_for_task_completion": True,
                "source_question_node_ids": [node_id],
                "required_artifact_types": ["analysis_stage_manifest"],
                "required_validator_ids": ["analysis.final_review"],
                "acceptance_criteria": [
                    {
                        "criterion_key": "reviewed_stage_present",
                        "criterion_type": "ARTIFACT_PRESENT",
                        "target": "analysis_stage_manifest",
                        "operator": "EXISTS",
                        "expected_value": True,
                    },
                    {
                        "criterion_key": "one_analysis_result",
                        "criterion_type": "MINIMUM_COUNT",
                        "target": "ANALYSIS_RESULT",
                        "operator": "GTE",
                        "expected_value": 1,
                    },
                ],
                "human_acceptance_required": False,
            }
        ],
    }


def _compiler(root: Path) -> DeliveryScopeContractCompiler:
    return DeliveryScopeContractCompiler(root, now=lambda: FIXED_NOW)


class DeliveryScopeContractCompilerTests(unittest.TestCase):
    def test_prospective_contract_binds_exact_sources_without_event_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-prospective")

            contract = _compiler(root).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )

            self.assertEqual(contract["contract_timing"], "PROSPECTIVE")
            self.assertEqual(
                contract["timing_evidence"],
                {
                    "contract_timing": "PROSPECTIVE",
                    "first_execution_event_id": None,
                    "occurred_at_utc": None,
                    "plan_id": None,
                    "plan_version": None,
                    "event_plan_in_selected_series": None,
                    "event_log_artifact": None,
                },
            )
            self.assertEqual(contract["graph_id"], graph.graph_id)
            self.assertEqual(contract["root_plan_id"], plan.plan_id)
            self.assertEqual(contract["created_at_utc"], FIXED_NOW.isoformat())
            self.assertIsNone(contract["approved_by"])
            self.assertIsNone(contract["researcher_decision_artifact"])
            self.assertEqual(
                PlanExecutionStore(root).events(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                ),
                (),
            )

            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "research_task_delivery_scope_contract.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(contract, schema, format_checker=jsonschema.FormatChecker())
            invalid_timestamp = copy.deepcopy(contract)
            invalid_timestamp["created_at_utc"] = ""
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(invalid_timestamp, schema)

            identity_payload = copy.deepcopy(contract)
            identity_payload["delivery_scope_contract_id"] = ""
            canonical = json.dumps(
                identity_payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            self.assertEqual(
                contract["delivery_scope_contract_id"],
                f"delivery_scope_contract_{hashlib.sha256(canonical).hexdigest()[:16]}",
            )

    def test_existing_execution_derives_retrospective_timing_and_log_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-retrospective")
            started, _ = PlanExecutionStore(
                root,
                now=lambda: FIXED_NOW - timedelta(minutes=1),
            ).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )

            contract = _compiler(root).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(graph, plan),
            )

            timing = contract["timing_evidence"]
            self.assertEqual(contract["contract_timing"], "RETROSPECTIVE_MIGRATION")
            self.assertEqual(timing["first_execution_event_id"], started.event_id)
            self.assertEqual(timing["occurred_at_utc"], started.occurred_at_utc)
            self.assertEqual(timing["plan_id"], plan.plan_id)
            self.assertTrue(timing["event_plan_in_selected_series"])
            log_path = root / timing["event_log_artifact"]["relative_path"]
            content = log_path.read_bytes()
            self.assertEqual(
                timing["event_log_artifact"]["sha256"],
                hashlib.sha256(content).hexdigest(),
            )
            self.assertEqual(timing["event_log_artifact"]["byte_size"], len(content))
            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "research_task_delivery_scope_contract.schema.json"
                ).read_text(encoding="utf-8")
            )
            invalid_timestamp = copy.deepcopy(contract)
            invalid_timestamp["timing_evidence"]["occurred_at_utc"] = "yesterday"
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(invalid_timestamp, schema)

    def test_multiple_matching_roots_require_reason_and_disclose_nonselected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-roots")
            other = replace(plan, plan_id="plan_0000000000000000")
            ResearchPlanStore(root).persist(other)

            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "Multiple matching roots require",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=_proposal(graph, plan),
                )

            contract = _compiler(root).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(
                    graph,
                    plan,
                    root_reason="Use the original capability-retrieval result.",
                ),
            )
            self.assertEqual(
                contract["non_selected_root_plan_ids"],
                [other.plan_id],
            )

    def test_scope_cannot_omit_records_or_use_one_way_delivery_binding(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-bindings")
            missing_records = _proposal(graph, plan)
            missing_records["scope_items"][0]["expected_record_bindings"] = []
            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "expected record bindings",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=missing_records,
                )

            one_way = _proposal(graph, plan)
            one_way["scope_items"][0]["required_delivery_keys"] = []
            one_way["delivery_items"][0]["required_for_task_completion"] = False
            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "Required included scope",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=one_way,
                )

    def test_required_scope_rejects_nonrequired_delivery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-nonrequired-delivery",
            )
            proposal = _proposal(graph, plan)
            proposal["delivery_items"][0]["required_for_task_completion"] = False

            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "must be required",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=proposal,
                )

    def test_minimum_count_must_match_and_not_weaken_scope_binding(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-count")
            unknown_target = _proposal(graph, plan)
            unknown_target["delivery_items"][0]["acceptance_criteria"][1][
                "target"
            ] = "SOURCE_EVIDENCE"
            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "not declared by a source scope item",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=unknown_target,
                )

            weakened = _proposal(graph, plan)
            weakened["scope_items"][0]["expected_record_bindings"][0][
                "required_min_count"
            ] = 2
            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "weakens its source scope binding",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=weakened,
                )

    def test_non_utc_execution_event_fails_closed_before_timing_sort(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-event-utc")
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )
            log_path = (
                root
                / plan.task_id
                / "plans"
                / plan.plan_id
                / "execution"
                / "events.jsonl"
            )
            event = json.loads(log_path.read_text(encoding="utf-8"))
            event["occurred_at_utc"] = "2026-08-02T20:00:00+08:00"
            log_path.write_text(
                json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "occurred_at_utc must be UTC",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=_proposal(graph, plan),
                )

    def test_retrospective_contract_rejects_clock_before_execution(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-clock-order")
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )
            compiler = DeliveryScopeContractCompiler(
                root,
                now=lambda: datetime(2020, 1, 1, tzinfo=UTC),
            )

            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "creation must follow first execution",
            ):
                compiler.compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=_proposal(graph, plan),
                )

    def test_other_root_execution_is_disclosed_as_out_of_selected_series(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-other-series")
            other = replace(plan, plan_id="plan_1111111111111111")
            ResearchPlanStore(root).persist(other)
            started, _ = PlanExecutionStore(
                root,
                now=lambda: FIXED_NOW - timedelta(minutes=1),
            ).start_attempt(
                plan=other,
                work_node_id=other.nodes[0].work_node_id,
            )

            contract = _compiler(root).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=_proposal(
                    graph,
                    plan,
                    root_reason="Use the original capability-retrieval result.",
                ),
            )

            timing = contract["timing_evidence"]
            self.assertEqual(timing["first_execution_event_id"], started.event_id)
            self.assertEqual(timing["plan_id"], other.plan_id)
            self.assertFalse(timing["event_plan_in_selected_series"])

    def test_executed_plan_with_missing_parent_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-orphan")
            orphan = replace(
                plan,
                schema_version="2.0.0",
                plan_id="plan_0000000000000000",
                plan_version=2,
                parent_plan_id="plan_3333333333333333",
                parent_plan_version=1,
            )
            orphan = replace(
                orphan,
                plan_id=derive_revision_plan_id(orphan),
            )
            ResearchPlanStore(root).persist(orphan)
            PlanExecutionStore(root).start_attempt(
                plan=orphan,
                work_node_id=orphan.nodes[0].work_node_id,
            )

            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "lineage parent is absent",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=_proposal(graph, plan),
                )

    def test_minimum_count_sums_distinct_source_scope_requirements(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "scope-multi-source"
            intent, graph, review = _two_node_sources()
            bundle = TaskDecompositionBundleStore(root).persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            capability_registry, _ = synthetic_analysis_registries(root)
            plan = ResearchPlanBuilder(capability_registry).build(
                task_id=task_id,
                graph=graph,
                review=review,
                selections=tuple(
                    CapabilitySelection(
                        node_id=node.node_id,
                        capability_id="pca.survival.tp53_pfs",
                        version="0.1.0",
                    )
                    for node in graph.nodes
                ),
                experimental_approvals=("pca.survival.tp53_pfs@0.1.0",),
            )
            ResearchPlanStore(root).persist(plan)
            proposal = _proposal(graph, plan)
            second_scope = copy.deepcopy(proposal["scope_items"][0])
            second_scope["question_node_id"] = graph.nodes[1].node_id
            second_scope["expected_record_bindings"][0][
                "question_node_id"
            ] = graph.nodes[1].node_id
            proposal["scope_items"].append(second_scope)
            proposal["delivery_items"][0]["source_question_node_ids"].append(
                graph.nodes[1].node_id
            )

            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "weakens its source scope binding",
            ):
                _compiler(root).compile_initial(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=proposal,
                )

            proposal["delivery_items"][0]["acceptance_criteria"][1][
                "expected_value"
            ] = 2
            contract = _compiler(root).compile_initial(
                task_id=task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=proposal,
            )
            self.assertEqual(len(contract["scope_items"]), 2)

    def test_scope_researcher_confirmation_requires_human_delivery_criterion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(
                root,
                "scope-human-confirmation",
            )
            proposal = _proposal(graph, plan)
            proposal["scope_items"][0]["researcher_confirmation_required"] = True
            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "requires a human-accepted delivery",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=proposal,
                )

            proposal["delivery_items"][0]["human_acceptance_required"] = True
            proposal["delivery_items"][0]["acceptance_criteria"].append(
                {
                    "criterion_key": "researcher_accepts_delivery",
                    "criterion_type": "RESEARCHER_CONFIRMATION",
                    "target": "DELIVERY_ITEM_ACCEPTED",
                    "operator": "EQ",
                    "expected_value": True,
                }
            )
            contract = _compiler(root).compile_initial(
                task_id=plan.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                proposal=proposal,
            )
            self.assertTrue(contract["delivery_items"][0]["human_acceptance_required"])

    def test_contract_identity_is_order_independent_and_scope_ids_are_task_bound(self) -> None:
        with tempfile.TemporaryDirectory() as first_temp:
            first_root = Path(first_temp)
            first_bundle, first_graph, first_plan = _persist_sources_and_plan(
                first_root,
                "scope-order-a",
            )
            proposal = _proposal(first_graph, first_plan)
            node_id = first_graph.nodes[0].node_id
            proposal["scope_items"][0]["required_delivery_keys"].append(
                "methods_bundle"
            )
            proposal["delivery_items"].append(
                {
                    "delivery_key": "methods_bundle",
                    "delivery_type": "METHODS_AND_REPRODUCIBILITY_BUNDLE",
                    "description": "Reproducible methods and source material.",
                    "required_for_task_completion": True,
                    "source_question_node_ids": [node_id],
                    "required_artifact_types": ["methods_manifest"],
                    "required_validator_ids": [],
                    "acceptance_criteria": [
                        {
                            "criterion_key": "methods_present",
                            "criterion_type": "ARTIFACT_PRESENT",
                            "target": "methods_manifest",
                            "operator": "EXISTS",
                            "expected_value": True,
                        }
                    ],
                    "human_acceptance_required": False,
                }
            )
            forward = _compiler(first_root).compile_initial(
                task_id=first_plan.task_id,
                decomposition_bundle_id=first_bundle.decomposition_bundle_id,
                proposal=proposal,
            )
            reordered = copy.deepcopy(proposal)
            reordered["scope_items"][0]["required_delivery_keys"].reverse()
            reordered["scope_items"][0]["expected_record_bindings"][0][
                "join_fields"
            ].reverse()
            reordered["delivery_items"].reverse()
            reordered["delivery_items"][1]["acceptance_criteria"].reverse()
            reverse = _compiler(first_root).compile_initial(
                task_id=first_plan.task_id,
                decomposition_bundle_id=first_bundle.decomposition_bundle_id,
                proposal=reordered,
            )
            self.assertEqual(reverse, forward)

            with tempfile.TemporaryDirectory() as second_temp:
                second_root = Path(second_temp)
                second_bundle, second_graph, second_plan = _persist_sources_and_plan(
                    second_root,
                    "scope-order-b",
                )
                second = _compiler(second_root).compile_initial(
                    task_id=second_plan.task_id,
                    decomposition_bundle_id=second_bundle.decomposition_bundle_id,
                    proposal=_proposal(second_graph, second_plan),
                )
            self.assertNotEqual(
                forward["scope_items"][0]["scope_item_id"],
                second["scope_items"][0]["scope_item_id"],
            )

    def test_acceptance_criterion_semantics_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, graph, plan = _persist_sources_and_plan(root, "scope-criterion")
            proposal = _proposal(graph, plan)
            proposal["delivery_items"][0]["acceptance_criteria"][1][
                "expected_value"
            ] = 0

            with self.assertRaisesRegex(
                DeliveryScopeContractError,
                "proposal.schema.json|criterion type, operator",
            ):
                _compiler(root).compile_initial(
                    task_id=plan.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    proposal=proposal,
                )


if __name__ == "__main__":
    unittest.main()
