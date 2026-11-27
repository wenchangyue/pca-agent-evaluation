from __future__ import annotations

import copy
import hashlib
import json
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jsonschema

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.evidence.relevance import PubMedRelevanceWorkflow
from pca_research_agent.planning.evidence_completion_import import (
    EvidenceCompletionImportDeterministicChecker,
)
from pca_research_agent.planning.evidence_completion_import_decision import (
    EvidenceCompletionImportResearcherDecisionGate,
)
from pca_research_agent.planning.evidence_plan_candidate import (
    EvidenceAwarePlanCandidateCompiler,
    EvidenceAwarePlanCandidateError,
    EvidenceAwarePlanCandidateRequest,
    EvidenceCompletionDecisionReference,
    _canonical_lane_request,
    _validate_work_node_identity_collisions,
    evidence_aware_plan_candidate_request_from_payload,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidenceLaneProjector,
    EvidencePlanStage,
)
from tests.unit.test_delivery_scope_contract import _sources
from tests.unit.test_evidence_plan_projection import (
    SOURCE_TASK,
    _complete_request,
)
from tests.unit.test_relevance_screening import (
    _proposal,
    _review,
    _verified_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceAwarePlanCandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_unstarted_lane_compiles_three_identities_without_writes(self) -> None:
        bundle, graph = self._persist_question_source("candidate-unstarted")
        lane = EvidenceLaneProjectionRequest(
            task_id="candidate-unstarted",
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
        )
        request = EvidenceAwarePlanCandidateRequest(
            decomposition_bundle_id=bundle.decomposition_bundle_id,
            evidence_lane=lane,
        )
        compiler = EvidenceAwarePlanCandidateCompiler(self.root)
        before = _tree_snapshot(self.root)
        result = compiler.compile(request)
        repeated = compiler.compile(request)

        self.assertEqual(result, repeated)
        self.assertEqual(before, _tree_snapshot(self.root))
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["target_plan_schema_version"], "5.0.0")
        self.assertEqual(len(result["nodes"]), 5)
        self.assertEqual(len(result["edges"]), 4)
        self.assertEqual(
            [node["candidate_status"] for node in result["nodes"]],
            [
                "COMPLETION_SOURCE_NOT_READY",
                "COMPLETION_SOURCE_NOT_READY",
                "COMPLETION_SOURCE_NOT_READY",
                "WORK_UNIT_IDENTITY_NOT_READY",
                "WORK_UNIT_IDENTITY_NOT_READY",
            ],
        )
        self.assertEqual(
            [node["work_node_candidate"] is not None for node in result["nodes"]],
            [True, True, True, False, False],
        )
        self.assertFalse(result["authority"]["candidate_persisted"])
        self.assertFalse(result["authority"]["can_persist_plan"])
        self.assertFalse(result["authority"]["can_execute"])
        self.assertFalse(
            result["authority"]["can_materialize_work_node_completion"]
        )
        self.assertFalse((self.root / lane.task_id / "plans").exists())
        self._validate_schema(result)
        self._assert_recalculable_identities(result)

    def test_current_approve_binds_exact_relevance_decision_only(self) -> None:
        bundle, lane, check_id, decision_id = self._relevance_decision_fixture(
            action="APPROVE"
        )
        before = _tree_snapshot(self.root)
        registry = CapabilityRegistry()
        compiler = EvidenceAwarePlanCandidateCompiler(
            self.root,
            capability_registry=registry,
        )
        result = compiler.compile(
            EvidenceAwarePlanCandidateRequest(
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                evidence_lane=lane,
                decision_references=(
                    EvidenceCompletionDecisionReference(
                        stage=EvidencePlanStage.RELEVANCE,
                        completion_import_check_id=check_id,
                        completion_import_researcher_decision_id=decision_id,
                    ),
                ),
            )
        )

        self.assertEqual(before, _tree_snapshot(self.root))
        self.assertIs(compiler._projector._capability_registry, registry)
        self.assertIs(
            compiler._decisions._check_store._projector._capability_registry,
            registry,
        )
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(
            [node["candidate_status"] for node in result["nodes"]],
            [
                "COMPLETION_SOURCE_NOT_READY",
                "COMPLETION_SOURCE_NOT_READY",
                "DEPENDENCY_COMPLETION_SOURCE_NOT_READY",
                "WORK_UNIT_IDENTITY_NOT_READY",
                "WORK_UNIT_IDENTITY_NOT_READY",
            ],
        )
        relevance = result["nodes"][2]
        self.assertEqual(relevance["decision_binding"]["action"], "APPROVE")
        self.assertEqual(
            relevance["decision_binding"]["researcher_identity_assurance"],
            "SELF_DECLARED_UNVERIFIED",
        )
        self.assertEqual(
            relevance["decision_binding"]["check_artifact_sha256"],
            relevance["decision_binding"]["check_artifact"]["sha256"],
        )
        self.assertFalse(relevance["plan_scientific_review_input_complete"])
        self.assertFalse(relevance["upstream_completion_source_ready"])
        self.assertFalse(relevance["completion_source_chain_ready"])
        self.assertFalse(relevance["can_persist_plan"])
        self.assertFalse(relevance["can_materialize_work_node_completion"])
        self.assertEqual(
            result["next_stage"], "ESTABLISH_CURRENT_EVIDENCE_SOURCE_PROVENANCE"
        )
        self._validate_schema(result)
        self._assert_recalculable_identities(result)

    def test_current_reject_remains_closed_and_not_review_ready(self) -> None:
        bundle, lane, check_id, decision_id = self._relevance_decision_fixture(
            action="REJECT"
        )
        result = EvidenceAwarePlanCandidateCompiler(self.root).compile(
            EvidenceAwarePlanCandidateRequest(
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                evidence_lane=lane,
                decision_references=(
                    EvidenceCompletionDecisionReference(
                        stage=EvidencePlanStage.RELEVANCE,
                        completion_import_check_id=check_id,
                        completion_import_researcher_decision_id=decision_id,
                    ),
                ),
            )
        )

        relevance = result["nodes"][2]
        self.assertEqual(
            relevance["candidate_status"], "RESEARCHER_DECISION_REJECTED"
        )
        self.assertEqual(relevance["decision_binding"]["action"], "REJECT")
        self.assertFalse(relevance["plan_scientific_review_input_complete"])
        self.assertFalse(result["authority"]["can_request_plan_scientific_review"])
        self._validate_schema(result)

    def test_wrong_exact_decision_id_fails_closed_without_writes(self) -> None:
        bundle, lane, check_id, _ = self._relevance_decision_fixture(action="APPROVE")
        request = EvidenceAwarePlanCandidateRequest(
            decomposition_bundle_id=bundle.decomposition_bundle_id,
            evidence_lane=lane,
            decision_references=(
                EvidenceCompletionDecisionReference(
                    stage=EvidencePlanStage.RELEVANCE,
                    completion_import_check_id=check_id,
                    completion_import_researcher_decision_id=(
                        "completion_import_decision_0000000000000000"
                    ),
                ),
            ),
        )
        before = _tree_snapshot(self.root)
        with self.assertRaisesRegex(
            EvidenceAwarePlanCandidateError,
            "EXACT_DECISION_BINDING_MISMATCH",
        ):
            EvidenceAwarePlanCandidateCompiler(self.root).compile(request)
        self.assertEqual(before, _tree_snapshot(self.root))

    def test_decision_reference_for_nonready_stage_fails_before_store_load(self) -> None:
        bundle, graph = self._persist_question_source("candidate-foreign-decision")
        lane = EvidenceLaneProjectionRequest(
            task_id="candidate-foreign-decision",
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
        )
        with self.assertRaisesRegex(
            EvidenceAwarePlanCandidateError,
            "DECISION_WITHOUT_CURRENT_IMPORT_CANDIDATE",
        ):
            EvidenceAwarePlanCandidateCompiler(self.root).compile(
                EvidenceAwarePlanCandidateRequest(
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    evidence_lane=lane,
                    decision_references=(
                        EvidenceCompletionDecisionReference(
                            stage=EvidencePlanStage.SEARCH,
                            completion_import_check_id=(
                                "completion_import_check_0000000000000000"
                            ),
                            completion_import_researcher_decision_id=(
                                "completion_import_decision_0000000000000000"
                            ),
                        ),
                    ),
                )
            )

    def test_exact_lane_ids_change_candidate_identity(self) -> None:
        task_id = "candidate-two-lanes"
        bundle, graph = self._persist_question_source(task_id)
        _, evidence_a, citation_a = _verified_bundle(
            self.root,
            task_id=task_id,
            fetched_title="First verified citation title",
        )
        _, evidence_b, citation_b = _verified_bundle(
            self.root,
            task_id=task_id,
            fetched_title="Second verified citation title",
        )
        self.assertNotEqual(
            (evidence_a.manifest_id, citation_a.verification_id),
            (evidence_b.manifest_id, citation_b.verification_id),
        )
        compiler = EvidenceAwarePlanCandidateCompiler(self.root)

        def compile_lane(citation_id: str) -> dict[str, object]:
            return compiler.compile(
                EvidenceAwarePlanCandidateRequest(
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    evidence_lane=EvidenceLaneProjectionRequest(
                        task_id=task_id,
                        research_question_graph_id=graph.graph_id,
                        research_question_node_id=graph.nodes[0].node_id,
                        evidence_manifest_id=(
                            evidence_a.manifest_id
                            if citation_id == citation_a.verification_id
                            else evidence_b.manifest_id
                        ),
                        citation_verification_id=citation_id,
                    ),
                )
            )

        first = compile_lane(citation_a.verification_id)
        second = compile_lane(citation_b.verification_id)
        self.assertNotEqual(
            first["evidence_aware_plan_candidate_id"],
            second["evidence_aware_plan_candidate_id"],
        )
        self.assertNotEqual(first["candidate_sha256"], second["candidate_sha256"])
        self.assertNotEqual(
            first["evidence_lane_binding"], second["evidence_lane_binding"]
        )

    def test_equivalent_target_claim_whitespace_has_one_candidate_identity(self) -> None:
        compact_request = _complete_request()
        spaced_request = replace(
            compact_request,
            target_claim="  " + "   ".join(compact_request.target_claim.split()) + "  ",
        )
        compact = _canonical_lane_request(compact_request)
        spaced = _canonical_lane_request(spaced_request)
        self.assertEqual(compact, spaced)
        self.assertEqual(
            compact["target_claim"],
            compact_request.target_claim,
        )

    def test_host_payload_parser_is_exact_and_rejects_coercion(self) -> None:
        request = EvidenceAwarePlanCandidateRequest(
            decomposition_bundle_id="decomposition_0123456789abcdef",
            evidence_lane=_complete_request(),
            decision_references=(
                EvidenceCompletionDecisionReference(
                    stage=EvidencePlanStage.SEARCH,
                    completion_import_check_id=(
                        "completion_import_check_0123456789abcdef"
                    ),
                    completion_import_researcher_decision_id=(
                        "completion_import_decision_fedcba9876543210"
                    ),
                ),
            ),
        )
        payload = {
            "decomposition_bundle_id": request.decomposition_bundle_id,
            "evidence_lane": _canonical_lane_request(request.evidence_lane),
            "decision_references": [
                {
                    "stage": reference.stage.value,
                    "completion_import_check_id": (
                        reference.completion_import_check_id
                    ),
                    "completion_import_researcher_decision_id": (
                        reference.completion_import_researcher_decision_id
                    ),
                }
                for reference in request.decision_references
            ],
        }
        self.assertEqual(
            evidence_aware_plan_candidate_request_from_payload(payload),
            request,
        )

        extra = copy.deepcopy(payload)
        extra["unknown"] = True
        with self.assertRaisesRegex(ValueError, "missing or unknown fields"):
            evidence_aware_plan_candidate_request_from_payload(extra)

        coerced = copy.deepcopy(payload)
        coerced["evidence_lane"]["appraisal_id"] = 17
        with self.assertRaisesRegex(TypeError, "appraisal_id"):
            evidence_aware_plan_candidate_request_from_payload(coerced)

    def test_tampered_decision_or_terminal_fails_current_state_revalidation(self) -> None:
        with self.subTest(source="decision"):
            bundle, lane, check_id, decision_id = self._relevance_decision_fixture(
                action="APPROVE"
            )
            decision_path = (
                self.root
                / lane.task_id
                / "completion_import_decisions"
                / check_id
                / "completion_import_researcher_decision.json"
            )
            decision_path.write_bytes(b" " + decision_path.read_bytes())
            before = _tree_snapshot(self.root)
            with self.assertRaisesRegex(
                EvidenceAwarePlanCandidateError,
                "EXACT_DECISION_NOT_CURRENT",
            ):
                EvidenceAwarePlanCandidateCompiler(self.root).compile(
                    EvidenceAwarePlanCandidateRequest(
                        decomposition_bundle_id=bundle.decomposition_bundle_id,
                        evidence_lane=lane,
                        decision_references=(
                            EvidenceCompletionDecisionReference(
                                stage=EvidencePlanStage.RELEVANCE,
                                completion_import_check_id=check_id,
                                completion_import_researcher_decision_id=decision_id,
                            ),
                        ),
                    )
                )
            self.assertEqual(before, _tree_snapshot(self.root))

        self._temporary.cleanup()
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        with self.subTest(source="terminal"):
            bundle, lane, check_id, decision_id = self._relevance_decision_fixture(
                action="APPROVE"
            )
            projection = EvidenceLaneProjector(self.root).project(lane)
            terminal = projection["nodes"][2]["completion_import_candidate"][
                "source_terminal"
            ]["terminal_manifest"]
            terminal_path = self.root / str(terminal["relative_path"])
            terminal_path.write_bytes(b" " + terminal_path.read_bytes())
            before = _tree_snapshot(self.root)
            with self.assertRaisesRegex(
                EvidenceAwarePlanCandidateError,
                "CURRENT_EVIDENCE_PROJECTION_INVALID",
            ):
                EvidenceAwarePlanCandidateCompiler(self.root).compile(
                    EvidenceAwarePlanCandidateRequest(
                        decomposition_bundle_id=bundle.decomposition_bundle_id,
                        evidence_lane=lane,
                        decision_references=(
                            EvidenceCompletionDecisionReference(
                                stage=EvidencePlanStage.RELEVANCE,
                                completion_import_check_id=check_id,
                                completion_import_researcher_decision_id=decision_id,
                            ),
                        ),
                    )
                )
            self.assertEqual(before, _tree_snapshot(self.root))

    def test_missing_or_mismatched_question_source_fails_closed(self) -> None:
        shutil.copytree(
            PROJECT_ROOT / "runs" / SOURCE_TASK,
            self.root / SOURCE_TASK,
        )
        lane = _complete_request()
        before = _tree_snapshot(self.root)
        with self.assertRaisesRegex(
            EvidenceAwarePlanCandidateError,
            "QUESTION_SOURCE_NOT_READY",
        ):
            EvidenceAwarePlanCandidateCompiler(self.root).compile(
                EvidenceAwarePlanCandidateRequest(
                    decomposition_bundle_id="decomposition_0000000000000000",
                    evidence_lane=lane,
                )
            )
        self.assertEqual(before, _tree_snapshot(self.root))

        bundle, graph = self._persist_question_source("question-mismatch")
        mismatched = EvidenceLaneProjectionRequest(
            task_id="question-mismatch",
            research_question_graph_id=f"{graph.graph_id}-different",
            research_question_node_id=graph.nodes[0].node_id,
        )
        with self.assertRaisesRegex(
            EvidenceAwarePlanCandidateError,
            "QUESTION_SOURCE_MISMATCH",
        ):
            EvidenceAwarePlanCandidateCompiler(self.root).compile(
                EvidenceAwarePlanCandidateRequest(
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    evidence_lane=mismatched,
                )
            )

    def test_schema_rejects_authority_elevation(self) -> None:
        bundle, graph = self._persist_question_source("candidate-schema")
        result = EvidenceAwarePlanCandidateCompiler(self.root).compile(
            EvidenceAwarePlanCandidateRequest(
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                evidence_lane=EvidenceLaneProjectionRequest(
                    task_id="candidate-schema",
                    research_question_graph_id=graph.graph_id,
                    research_question_node_id=graph.nodes[0].node_id,
                ),
            )
        )
        schema = _schema()
        for path in (
            ("authority", "can_persist_plan"),
            ("authority", "can_execute"),
            ("authority", "can_materialize_work_node_completion"),
        ):
            with self.subTest(path=path):
                changed = copy.deepcopy(result)
                changed[path[0]][path[1]] = True
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(changed, schema)

    def test_projection_authority_elevation_fails_closed(self) -> None:
        bundle, graph = self._persist_question_source("candidate-projection")
        lane = EvidenceLaneProjectionRequest(
            task_id="candidate-projection",
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
        )
        compiler = EvidenceAwarePlanCandidateCompiler(self.root)
        projection = EvidenceLaneProjector(self.root).project(lane)
        projection["authority"]["can_materialize_work_node_completion"] = True
        with (
            patch.object(compiler._projector, "project", return_value=projection),
            self.assertRaisesRegex(
                EvidenceAwarePlanCandidateError,
                "projection envelope or authority differs",
            ),
        ):
            compiler.compile(
                EvidenceAwarePlanCandidateRequest(
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    evidence_lane=lane,
                )
            )

    def test_projection_descriptor_mismatch_fails_closed(self) -> None:
        bundle, graph = self._persist_question_source("candidate-descriptor")
        lane = EvidenceLaneProjectionRequest(
            task_id="candidate-descriptor",
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
        )
        compiler = EvidenceAwarePlanCandidateCompiler(self.root)
        projection = EvidenceLaneProjector(self.root).project(lane)
        projection["nodes"][0]["maturity"] = "AVAILABLE"
        with (
            patch.object(compiler._projector, "project", return_value=projection),
            self.assertRaisesRegex(
                EvidenceAwarePlanCandidateError,
                "CURRENT_REGISTRY_MISMATCH",
            ),
        ):
            compiler.compile(
                EvidenceAwarePlanCandidateRequest(
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                    evidence_lane=lane,
                )
            )

    def test_unavailable_current_capability_blocks_candidate(self) -> None:
        bundle, graph = self._persist_question_source("candidate-unavailable")
        registry_root = Path(self._temporary.name) / "custom-registry"
        capability_root = registry_root / "capabilities"
        shutil.copytree(PROJECT_ROOT / "registry" / "capabilities", capability_root)
        descriptor_path = capability_root / "pubmed_evidence_search.json"
        descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
        descriptor["maturity"] = "UNAVAILABLE"
        descriptor["adapter"] = None
        descriptor["workflow"] = None
        descriptor["test_evidence"] = []
        descriptor["availability_reason"] = "Unavailable in this current fixture."
        descriptor_path.write_text(
            json.dumps(descriptor, ensure_ascii=False),
            encoding="utf-8",
        )
        registry = CapabilityRegistry(
            registry_path=capability_root,
            selection_policy_registry_path=(
                PROJECT_ROOT / "registry" / "capability_policies" / "selection.json"
            ),
            playbook_registry_path=PROJECT_ROOT / "registry" / "research_playbooks",
        )
        result = EvidenceAwarePlanCandidateCompiler(
            self.root,
            capability_registry=registry,
        ).compile(
            EvidenceAwarePlanCandidateRequest(
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                evidence_lane=EvidenceLaneProjectionRequest(
                    task_id="candidate-unavailable",
                    research_question_graph_id=graph.graph_id,
                    research_question_node_id=graph.nodes[0].node_id,
                ),
            )
        )
        self.assertEqual(
            result["nodes"][0]["candidate_status"],
            "CAPABILITY_NOT_PLAN_ELIGIBLE",
        )
        self.assertIsNone(result["nodes"][0]["work_node_candidate"])
        self.assertEqual(result["next_stage"], "REVIEW_CURRENT_CAPABILITY_REGISTRY")
        self._validate_schema(result)

    def test_duplicate_or_colliding_work_node_identity_fails_closed(self) -> None:
        duplicate = {
            EvidencePlanStage.SEARCH: {
                "work_node_id": "work_1111111111111111",
                "work_node_identity_sha256": "1" * 64,
            },
            EvidencePlanStage.CITATION: {
                "work_node_id": "work_1111111111111111",
                "work_node_identity_sha256": "1" * 64,
            },
        }
        with self.assertRaisesRegex(
            EvidenceAwarePlanCandidateError,
            "DUPLICATE_WORK_NODE_IDENTITY",
        ):
            _validate_work_node_identity_collisions(duplicate)

        collision = copy.deepcopy(duplicate)
        collision[EvidencePlanStage.CITATION]["work_node_identity_sha256"] = "2" * 64
        with self.assertRaisesRegex(
            EvidenceAwarePlanCandidateError,
            "WORK_NODE_ID_COLLISION",
        ):
            _validate_work_node_identity_collisions(collision)

    def _persist_question_source(self, task_id: str):
        intent, graph, review = _sources()
        bundle = TaskDecompositionBundleStore(self.root).persist(
            task_id=task_id,
            intent=intent,
            question_graph=graph,
            scientific_review=review,
            source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
        )
        return bundle, graph

    def _relevance_decision_fixture(self, *, action: str):
        task_id = f"candidate-{action.casefold()}"
        bundle, graph = self._persist_question_source(task_id)
        evidence_store, evidence, citation = _verified_bundle(
            self.root,
            task_id=task_id,
        )
        workflow = PubMedRelevanceWorkflow(evidence_store=evidence_store)
        prepared = workflow.prepare(
            task_id=task_id,
            evidence_manifest_id=evidence.manifest_id,
            citation_verification_id=citation.verification_id,
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
            research_question=graph.nodes[0].question,
        )
        workflow_id = str(prepared["run_state"]["workflow_id"])
        workflow.submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            relevance_proposal=_proposal(workflow_id),
        )
        final = workflow.finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=_review(workflow_id),
        )
        screening_id = str(final["relevance_screening_manifest"]["screening_id"])
        lane = EvidenceLaneProjectionRequest(
            task_id=task_id,
            research_question_graph_id=graph.graph_id,
            research_question_node_id=graph.nodes[0].node_id,
            evidence_manifest_id=evidence.manifest_id,
            citation_verification_id=citation.verification_id,
            relevance_workflow_id=workflow_id,
            relevance_screening_id=screening_id,
        )
        projected = EvidenceLaneProjector(self.root).project(lane)
        candidate = projected["nodes"][2]["completion_import_candidate"]
        checked = EvidenceCompletionImportDeterministicChecker(self.root).prepare(
            request=lane,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=str(
                candidate["completion_import_candidate_id"]
            ),
            candidate_sha256=str(candidate["candidate_sha256"]),
        )
        check_id = str(
            checked["completion_import_check"]["completion_import_check_id"]
        )
        decided = EvidenceCompletionImportResearcherDecisionGate(self.root).decide(
            request=lane,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_check_id=check_id,
            action=action,
            researcher_id="fixture-researcher",
            decision_reason=f"{action} exact source for candidate test.",
            reviewed_exact_deterministic_check=True,
            reviewed_exact_candidate_and_work_unit_binding=True,
            confirms_current_state_revalidation_required=True,
            confirms_scientific_truth_not_assessed=True,
            confirms_no_completion_or_dependent_release=True,
        )
        decision_id = str(
            decided["completion_import_researcher_decision"][
                "completion_import_researcher_decision_id"
            ]
        )
        return bundle, lane, check_id, decision_id

    def _validate_schema(self, result: dict[str, object]) -> None:
        jsonschema.Draft202012Validator.check_schema(_schema())
        jsonschema.validate(result, _schema())

    def _assert_recalculable_identities(self, result: dict[str, object]) -> None:
        for node in result["nodes"]:
            work = node["work_node_candidate"]
            if work is None:
                continue
            identity = {
                "contract_version": work["contract_version"],
                "work_node_kind": work["work_node_kind"],
                "work_unit_binding_id": work["work_unit_binding_id"],
                "work_unit_identity_sha256": work["work_unit_identity_sha256"],
            }
            expected = hashlib.sha256(_canonical_bytes(identity)).hexdigest()
            self.assertEqual(work["work_node_identity_sha256"], expected)
            self.assertEqual(work["work_node_id"], f"work_{expected[:16]}")
            candidate = dict(work)
            candidate_sha256 = candidate.pop("work_node_candidate_sha256")
            self.assertEqual(
                candidate_sha256,
                hashlib.sha256(_canonical_bytes(candidate)).hexdigest(),
            )


def _schema() -> dict[str, object]:
    return json.loads(
        (
            PROJECT_ROOT / "schemas" / "evidence_aware_plan_candidate.schema.json"
        ).read_text(encoding="utf-8")
    )


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _tree_snapshot(root: Path) -> tuple[tuple[str, str], ...]:
    return tuple(
        (
            path.relative_to(root).as_posix(),
            "directory"
            if path.is_dir()
            else hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(root.rglob("*"))
    )


if __name__ == "__main__":
    unittest.main()
