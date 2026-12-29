from __future__ import annotations

import hashlib
import json
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import jsonschema

from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.claim_direction import (
    PubMedClaimDirectionWorkflow,
)
from pca_research_agent.evidence.claim_direction_models import ClaimDirectionManifest
from pca_research_agent.evidence.evidence_appraisal import (
    PubMedEvidenceAppraisalWorkflow,
)
from pca_research_agent.evidence.explicit_claim import (
    PubMedExplicitClaimBindingWorkflow,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceCompletionImportCandidateStatus,
    EvidenceLaneProjectionRequest,
    EvidenceLaneProjector,
    EvidencePlanNodeStatus,
    EvidencePlanProjectionError,
    EvidencePlanStage,
    EvidenceWorkUnitBindingStatus,
    EvidenceWorkUnitScope,
    _manifest_source,
    _projection_node_id,
    _validate_completion_import_candidate_collisions,
    _validate_work_unit_binding_collisions,
    _verify_manifest_lineage,
    derive_evidence_completion_import_candidate,
    derive_evidence_work_unit_binding,
)
from pca_research_agent.runtime.events import RunEventStore, _event_id
from tests.unit.test_relevance_screening import (
    PubMedRelevanceWorkflow,
    _prepare,
    _proposal,
    _review,
    _verified_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_TASK = "tp53-pfs-literature-20260808"
GRAPH_ID = "rqg_6a24ea8bff3e0f12"
QUESTION_NODE_ID = "single_gene_or_protein__clinical_association"
TARGET_CLAIM = (
    "In human prostate cancer, TP53 alterations are associated with shorter "
    "progression-free survival, radiographic progression-free survival, or an "
    "explicitly defined progression endpoint."
)
MODEL_PROVENANCE = {
    "provider": "OpenAI",
    "model": "gpt-5.6-sol",
    "mode": "CODEX_HOST",
    "reasoning_effort": "high",
}


class EvidencePlanProjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        shutil.copytree(PROJECT_ROOT / "runs" / SOURCE_TASK, self.root / SOURCE_TASK)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_real_tp53_lane_projects_five_verified_nodes_without_writes(self) -> None:
        before = _tree_snapshot(self.root)
        result = EvidenceLaneProjector(self.root).project(_complete_request())
        after = _tree_snapshot(self.root)

        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["schema_version"], "0.3.0")
        self.assertEqual(result["next_action"], "PREPARE_FULL_TEXT_APPRAISAL")
        self.assertEqual(before, after)
        self.assertEqual(len(result["nodes"]), 5)
        self.assertEqual(len(result["edges"]), 4)
        self.assertEqual(
            [node["stage"] for node in result["nodes"]],
            [stage.value for stage in EvidencePlanStage],
        )
        self.assertTrue(
            all(
                node["status"] == EvidencePlanNodeStatus.COMPLETED.value for node in result["nodes"]
            )
        )
        self.assertFalse(result["authority"]["projection_persisted"])
        self.assertFalse(result["authority"]["can_execute_via_analysis_plan_runtime"])
        self.assertFalse(result["authority"]["can_materialize_work_node_completion"])
        self.assertFalse(result["work_unit_identity_contract"]["can_materialize_work_nodes"])
        self.assertFalse(
            result["completion_import_contract"]["can_materialize_work_node_completions"]
        )
        self.assertEqual(result["completion_import_contract"]["ready_candidate_count"], 1)
        self.assertEqual(result["completion_import_contract"]["unresolved_candidate_count"], 4)
        self.assertEqual(
            result["work_unit_identity_contract"]["status_semantics"],
            "IDENTITY_INPUT_COMPLETENESS_ONLY",
        )
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())

        bindings = [node["work_unit_binding"] for node in result["nodes"]]
        self.assertEqual(
            [binding["binding_status"] for binding in bindings],
            ["READY", "READY", "READY", "LEGACY_UNBOUND", "LEGACY_UNBOUND"],
        )
        self.assertEqual(result["work_unit_identity_contract"]["ready_binding_count"], 3)
        self.assertEqual(result["work_unit_identity_contract"]["unresolved_binding_count"], 2)
        self.assertTrue(all(binding["identity_ready"] for binding in bindings[:3]))
        self.assertTrue(all(binding["work_unit_binding_id"] is None for binding in bindings[3:]))

        binding_schema = json.loads(
            (PROJECT_ROOT / "schemas" / "evidence_work_unit_binding.schema.json").read_text()
        )
        for binding in bindings:
            jsonschema.validate(binding, binding_schema)

        candidate_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "evidence_completion_import_candidate.schema.json"
            ).read_text()
        )
        candidates = [node["completion_import_candidate"] for node in result["nodes"]]
        self.assertEqual(
            [candidate["candidate_status"] for candidate in candidates],
            [
                "SOURCE_PROVENANCE_NOT_READY",
                "SOURCE_PROVENANCE_NOT_READY",
                "READY_FOR_DETERMINISTIC_CHECK",
                "IDENTITY_NOT_READY",
                "IDENTITY_NOT_READY",
            ],
        )
        self.assertTrue(candidates[2]["candidate_ready"])
        self.assertTrue(
            all(
                candidate["completion_import_candidate_id"] is None
                for index, candidate in enumerate(candidates)
                if index != 2
            )
        )
        self.assertEqual(
            [candidate["source_terminal"]["source_kind"] for candidate in candidates[:3]],
            [
                "IMMUTABLE_ARTIFACT_BUNDLE",
                "IMMUTABLE_ARTIFACT_BUNDLE",
                "HASH_CHAINED_WORKFLOW_TERMINAL",
            ],
        )
        self.assertEqual(
            candidates[2]["source_terminal"]["terminal_event_id"],
            result["nodes"][2]["last_event_id"],
        )
        self.assertEqual(
            candidates[2]["source_terminal"]["terminal_event_payload_sha256"],
            candidates[2]["source_terminal"]["terminal_manifest"]["sha256"],
        )
        self.assertTrue(
            all(not candidate["can_materialize_work_node_completion"] for candidate in candidates)
        )
        self.assertTrue(all(not candidate["releases_dependents"] for candidate in candidates))
        for candidate in candidates:
            jsonschema.validate(candidate, candidate_schema)

        relevance, direction, appraisal = result["nodes"][2:]
        self.assertEqual(relevance["authoritative_source"]["eligible_output_count"], 4)
        self.assertEqual(direction["authoritative_source"]["eligible_output_count"], 4)
        self.assertFalse(direction["authoritative_source"]["explicit_claim_bound"])
        self.assertEqual(appraisal["authoritative_source"]["eligible_output_count"], 4)
        self.assertIsNotNone(relevance["last_event_id"])
        self.assertIsNotNone(direction["last_event_id"])
        self.assertIsNotNone(appraisal["last_event_id"])

        with self.assertRaises(EvidencePlanProjectionError):
            self._project_read_only(
                replace(
                    _complete_request(),
                    claim_binding_workflow_id="claim_binding_1111111111111111",
                    claim_binding_id="claim_binding_result_1111111111111111",
                    direction_screening_id=None,
                    appraisal_workflow_id=None,
                    appraisal_id=None,
                )
            )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "Legacy direction terminal cannot accept",
        ):
            self._project_read_only(
                replace(
                    _complete_request(),
                    claim_binding_workflow_id="claim_binding_1111111111111111",
                    claim_binding_id="claim_binding_result_1111111111111111",
                )
            )

    def test_unstarted_lane_exposes_only_search_as_ready(self) -> None:
        result = self._project_read_only(
            EvidenceLaneProjectionRequest(
                task_id="unstarted-evidence-lane",
                research_question_graph_id=GRAPH_ID,
                research_question_node_id=QUESTION_NODE_ID,
            )
        )

        self.assertEqual(result["status"], "ACTIVE")
        self.assertEqual(result["next_action"], "COMPILE_AND_RUN_EVIDENCE_SEARCH")
        self.assertEqual(result["nodes"][0]["status"], "READY")
        self.assertTrue(
            all(node["status"] == "WAITING_FOR_UPSTREAM" for node in result["nodes"][1:])
        )
        self.assertTrue(
            all(
                node["completion_import_candidate"]["candidate_status"] == "NOT_TERMINAL"
                for node in result["nodes"]
            )
        )

    def test_approved_relevance_waits_for_an_explicit_claim(self) -> None:
        request = _complete_request()
        result = self._project_read_only(
            EvidenceLaneProjectionRequest(
                task_id=request.task_id,
                research_question_graph_id=request.research_question_graph_id,
                research_question_node_id=request.research_question_node_id,
                evidence_manifest_id=request.evidence_manifest_id,
                citation_verification_id=request.citation_verification_id,
                relevance_workflow_id=request.relevance_workflow_id,
                relevance_screening_id=request.relevance_screening_id,
            )
        )

        self.assertEqual(result["status"], "ACTIVE")
        self.assertEqual(result["next_action"], "PROPOSE_AND_REVIEW_EXPLICIT_CLAIM")
        self.assertEqual(
            result["nodes"][3]["status"],
            "WAITING_FOR_EXPLICIT_CLAIM",
        )
        self.assertEqual(result["nodes"][4]["status"], "WAITING_FOR_UPSTREAM")
        self.assertEqual(
            result["nodes"][3]["work_unit_binding"]["binding_status"],
            "WAITING_FOR_EXPLICIT_CLAIM",
        )
        self.assertEqual(
            result["nodes"][4]["work_unit_binding"]["binding_status"],
            "WAITING_FOR_EXPLICIT_CLAIM",
        )
        self.assertIsNone(result["nodes"][3]["work_unit_binding"]["work_unit_binding_id"])

    def test_search_and_citation_do_not_bind_an_unverified_question(self) -> None:
        request = _complete_request()
        result = self._project_read_only(
            EvidenceLaneProjectionRequest(
                task_id=request.task_id,
                research_question_graph_id="rqg_unverified_foreign_question",
                research_question_node_id="unverified_foreign_question_node",
                evidence_manifest_id=request.evidence_manifest_id,
                citation_verification_id=request.citation_verification_id,
            )
        )

        for node in result["nodes"][:2]:
            candidate = node["completion_import_candidate"]
            self.assertEqual(
                candidate["candidate_status"],
                "SOURCE_PROVENANCE_NOT_READY",
            )
            self.assertEqual(
                candidate["reason_code"],
                "SOURCE_QUESTION_OR_CAPABILITY_PROVENANCE_NOT_VERIFIED",
            )
            self.assertIsNone(candidate["completion_import_candidate_id"])
            self.assertFalse(candidate["source_terminal"]["question_binding_verified"])
            self.assertFalse(
                candidate["source_terminal"]["capability_provenance_verified"]
            )

    def test_blocked_claim_binding_is_not_misattributed_to_direction_terminal(self) -> None:
        workflow = PubMedExplicitClaimBindingWorkflow(runs_root=self.root)
        prepared = workflow.prepare(
            task_id=SOURCE_TASK,
            relevance_workflow_id="relevance_83c881c9853d071d",
            relevance_screening_id="screening_b2e727766c2160a8",
            attempt_label="blocked-completion-import-candidate",
        )
        workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
        pmid = prepared["model_request"]["external_data"]["records"][0]["pmid"]
        workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=workflow_id,
            explicit_claim_proposal={
                "schema_version": "1.0.0",
                "workflow_id": workflow_id,
                "model_provenance": MODEL_PROVENANCE,
                "claims": [
                    {
                        "candidate_id": "candidate_01",
                        "target_claim": TARGET_CLAIM,
                        "scope_statement": "Human prostate cancer progression endpoints.",
                        "rationale": "The formulation is explicit and testable.",
                        "source_pmids": [pmid],
                        "truth_status": "UNASSESSED",
                    }
                ],
            },
        )
        result = workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=workflow_id,
            explicit_claim_review={
                "schema_version": "1.0.0",
                "workflow_id": workflow_id,
                "independent_review": True,
                "model_provenance": MODEL_PROVENANCE,
                "claims": [
                    {
                        "candidate_id": "candidate_01",
                        "action": "BLOCK",
                        "final_target_claim": None,
                        "scope_statement": None,
                        "source_pmids": [],
                        "direction_screening_fit": False,
                        "rationale": "The formulation was independently blocked.",
                        "truth_status": "UNASSESSED",
                    }
                ],
            },
        )
        manifest = result["explicit_claim_binding_manifest"]
        projection = self._project_read_only(
            replace(
                _complete_request(),
                claim_binding_workflow_id=workflow_id,
                claim_binding_id=manifest["claim_binding_id"],
                claim_id=None,
                target_claim=None,
                direction_workflow_id=None,
                direction_screening_id=None,
                appraisal_workflow_id=None,
                appraisal_id=None,
            )
        )

        direction = projection["nodes"][3]
        self.assertEqual(direction["status"], "BLOCKED")
        self.assertEqual(direction["next_action"], "RESOLVE_EXPLICIT_CLAIM_FORMULATION")
        self.assertEqual(
            direction["completion_import_candidate"]["candidate_status"],
            "NOT_TERMINAL",
        )
        self.assertIsNone(direction["completion_import_candidate"]["source_terminal"])

    def test_partial_search_with_existing_citation_returns_degraded_preview(self) -> None:
        request = _complete_request()
        manifest_path = (
            self.root
            / SOURCE_TASK
            / "evidence"
            / str(request.evidence_manifest_id)
            / "evidence_manifest.json"
        )
        index_path = manifest_path.parent / "artifact_index.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "PARTIAL"
        content = (
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        manifest_path.write_bytes(content)
        index = json.loads(index_path.read_text(encoding="utf-8"))
        manifest_reference = next(
            item
            for item in index["files"]
            if item["artifact_type"] == "evidence_search_manifest"
        )
        manifest_reference["sha256"] = hashlib.sha256(content).hexdigest()
        manifest_reference["byte_size"] = len(content)
        index_path.write_text(
            json.dumps(index, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

        before = _tree_snapshot(self.root)
        projection = EvidenceLaneProjector(self.root).project(
            EvidenceLaneProjectionRequest(
                task_id=request.task_id,
                research_question_graph_id=request.research_question_graph_id,
                research_question_node_id=request.research_question_node_id,
                evidence_manifest_id=request.evidence_manifest_id,
                citation_verification_id=request.citation_verification_id,
            )
        )
        self.assertEqual(before, _tree_snapshot(self.root))
        self.assertEqual(projection["nodes"][0]["status"], "BLOCKED")
        self.assertEqual(projection["nodes"][1]["status"], "BLOCKED")
        for node in projection["nodes"][:2]:
            candidate = node["completion_import_candidate"]
            self.assertFalse(candidate["candidate_ready"])
            self.assertIsNone(candidate["completion_import_candidate_id"])
            self.assertEqual(candidate["source_terminal"]["disposition"], "BLOCKED")

    def test_terminal_event_without_result_identity_requires_recovery(self) -> None:
        request = _complete_request()
        result = self._project_read_only(
            EvidenceLaneProjectionRequest(
                task_id=request.task_id,
                research_question_graph_id=request.research_question_graph_id,
                research_question_node_id=request.research_question_node_id,
                evidence_manifest_id=request.evidence_manifest_id,
                citation_verification_id=request.citation_verification_id,
                relevance_workflow_id=request.relevance_workflow_id,
            )
        )

        self.assertEqual(result["status"], "RECOVERY_REQUIRED")
        self.assertEqual(
            result["next_action"],
            "RECOVER_RELEVANCE_SCREENING_TERMINAL",
        )
        self.assertEqual(result["nodes"][2]["status"], "RECOVERY_REQUIRED")
        self.assertEqual(result["nodes"][2]["authoritative_source"]["event_count"], 6)

    def test_claim_mismatch_fails_closed(self) -> None:
        request = _complete_request()
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "does not bind the requested evidence lane",
        ):
            EvidenceLaneProjector(self.root).project(
                replace(
                    request,
                    target_claim="TP53 is unrelated to progression.",
                )
            )

    def test_downstream_workflow_requires_exact_upstream_terminal(self) -> None:
        request = _complete_request()
        with self.assertRaisesRegex(
            ValueError,
            "requires relevance terminal identity",
        ):
            replace(
                request,
                relevance_screening_id=None,
                direction_screening_id=None,
                appraisal_workflow_id=None,
                appraisal_id=None,
            )

    def test_nonexistent_workflow_is_not_reported_as_recoverable(self) -> None:
        request = _complete_request()
        before = _tree_snapshot(self.root)
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "has no persisted events",
        ):
            EvidenceLaneProjector(self.root).project(
                replace(
                    request,
                    relevance_workflow_id="relevance_0000000000000000",
                    relevance_screening_id=None,
                    claim_id=None,
                    target_claim=None,
                    direction_workflow_id=None,
                    direction_screening_id=None,
                    appraisal_workflow_id=None,
                    appraisal_id=None,
                )
            )
        self.assertEqual(before, _tree_snapshot(self.root))

    def test_same_claim_text_with_distinct_claim_ids_has_distinct_branch_nodes(self) -> None:
        request = _complete_request()
        base = replace(
            request,
            claim_binding_workflow_id="claim_binding_1111111111111111",
            claim_binding_id="claim_binding_result_1111111111111111",
            direction_workflow_id=None,
            direction_screening_id=None,
            appraisal_workflow_id=None,
            appraisal_id=None,
        )
        second = replace(
            base,
            claim_binding_workflow_id="claim_binding_2222222222222222",
            claim_binding_id="claim_binding_result_2222222222222222",
            claim_id="claim_1111111111111111",
        )

        self.assertNotEqual(
            _projection_node_id(base, EvidencePlanStage.CLAIM_DIRECTION),
            _projection_node_id(second, EvidencePlanStage.CLAIM_DIRECTION),
        )
        self.assertNotEqual(
            _projection_node_id(base, EvidencePlanStage.APPRAISAL_READINESS),
            _projection_node_id(second, EvidencePlanStage.APPRAISAL_READINESS),
        )
        first_binding = derive_evidence_work_unit_binding(
            request=base,
            stage=EvidencePlanStage.CLAIM_DIRECTION,
            capability_id="pca.evidence.pubmed_claim_direction_screening",
            capability_version="0.1.0",
        )
        second_binding = derive_evidence_work_unit_binding(
            request=second,
            stage=EvidencePlanStage.CLAIM_DIRECTION,
            capability_id="pca.evidence.pubmed_claim_direction_screening",
            capability_version="0.1.0",
        )
        self.assertNotEqual(
            first_binding.work_unit_binding_id,
            second_binding.work_unit_binding_id,
        )
        self.assertNotEqual(first_binding.identity_sha256, second_binding.identity_sha256)

    def test_question_bindings_are_shared_across_claim_branches(self) -> None:
        request = _complete_request()
        first = replace(
            request,
            claim_binding_workflow_id="claim_binding_1111111111111111",
            claim_binding_id="claim_binding_result_1111111111111111",
        )
        second = replace(
            first,
            claim_binding_workflow_id="claim_binding_2222222222222222",
            claim_binding_id="claim_binding_result_2222222222222222",
            claim_id="claim_1111111111111111",
        )
        for stage, capability_id, capability_version in EvidenceLaneProjector._STAGES[:3]:
            first_binding = derive_evidence_work_unit_binding(
                request=first,
                stage=stage,
                capability_id=capability_id,
                capability_version=capability_version,
            )
            second_binding = derive_evidence_work_unit_binding(
                request=second,
                stage=stage,
                capability_id=capability_id,
                capability_version=capability_version,
            )
            self.assertEqual(first_binding, second_binding)
            self.assertEqual(first_binding.scope_kind, EvidenceWorkUnitScope.QUESTION_SHARED)
            self.assertEqual(first_binding.binding_status, EvidenceWorkUnitBindingStatus.READY)
            self.assertTrue(first_binding.identity_ready)
            self.assertFalse(first_binding.can_materialize_work_node)

    def test_two_reviewed_claims_share_question_units_and_fork_claim_units(self) -> None:
        workflow = PubMedExplicitClaimBindingWorkflow(runs_root=self.root)
        prepared = workflow.prepare(
            task_id=SOURCE_TASK,
            relevance_workflow_id="relevance_83c881c9853d071d",
            relevance_screening_id="screening_b2e727766c2160a8",
            attempt_label="two-claim-work-units",
        )
        workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
        pmids = [
            record["pmid"]
            for record in prepared["model_request"]["external_data"]["records"]
        ]
        pmid = pmids[0]
        second_claim = (
            "TP53 alterations are associated with adverse outcomes in human prostate cancer."
        )
        claims = (
            ("candidate_01", TARGET_CLAIM),
            ("candidate_02", second_claim),
        )
        workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=workflow_id,
            explicit_claim_proposal={
                "schema_version": "1.0.0",
                "workflow_id": workflow_id,
                "model_provenance": MODEL_PROVENANCE,
                "claims": [
                    {
                        "candidate_id": candidate_id,
                        "target_claim": target_claim,
                        "scope_statement": "Human prostate cancer outcomes.",
                        "rationale": "The formulation is explicit and testable.",
                        "source_pmids": [pmid],
                        "truth_status": "UNASSESSED",
                    }
                    for candidate_id, target_claim in claims
                ],
            },
        )
        result = workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=workflow_id,
            explicit_claim_review={
                "schema_version": "1.0.0",
                "workflow_id": workflow_id,
                "independent_review": True,
                "model_provenance": MODEL_PROVENANCE,
                "claims": [
                    {
                        "candidate_id": candidate_id,
                        "action": "AGREE",
                        "final_target_claim": target_claim,
                        "scope_statement": "Human prostate cancer outcomes.",
                        "source_pmids": [pmid],
                        "direction_screening_fit": True,
                        "rationale": "The formulation is suitable for direction screening.",
                        "truth_status": "UNASSESSED",
                    }
                    for candidate_id, target_claim in claims
                ],
            },
        )
        manifest = result["explicit_claim_binding_manifest"]
        projections = []
        for claim in manifest["claims"]:
            request = replace(
                _complete_request(),
                claim_binding_workflow_id=workflow_id,
                claim_binding_id=manifest["claim_binding_id"],
                claim_id=claim["claim_id"],
                target_claim=claim["target_claim"],
                direction_workflow_id=None,
                direction_screening_id=None,
                appraisal_workflow_id=None,
                appraisal_id=None,
            )
            projections.append(self._project_read_only(request))

        first_bindings = [
            node["work_unit_binding"]["work_unit_binding_id"] for node in projections[0]["nodes"]
        ]
        second_bindings = [
            node["work_unit_binding"]["work_unit_binding_id"] for node in projections[1]["nodes"]
        ]
        self.assertEqual(first_bindings[:3], second_bindings[:3])
        self.assertNotEqual(first_bindings[3], second_bindings[3])
        self.assertNotEqual(first_bindings[4], second_bindings[4])
        self.assertTrue(all(first_bindings))
        self.assertTrue(all(second_bindings))

    def test_work_unit_short_id_collision_fails_closed(self) -> None:
        request = replace(
            _complete_request(),
            claim_binding_workflow_id="claim_binding_1111111111111111",
            claim_binding_id="claim_binding_result_1111111111111111",
        )
        direction = derive_evidence_work_unit_binding(
            request=request,
            stage=EvidencePlanStage.CLAIM_DIRECTION,
            capability_id="pca.evidence.pubmed_claim_direction_screening",
            capability_version="0.1.0",
        )
        appraisal = derive_evidence_work_unit_binding(
            request=request,
            stage=EvidencePlanStage.APPRAISAL_READINESS,
            capability_id="pca.evidence.pubmed_evidence_appraisal_readiness",
            capability_version="0.1.0",
        )
        forged = replace(
            appraisal,
            work_unit_binding_id=direction.work_unit_binding_id,
        )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "short-ID collision",
        ):
            _validate_work_unit_binding_collisions(
                [
                    SimpleNamespace(work_unit_binding=direction),
                    SimpleNamespace(work_unit_binding=forged),
                ]
            )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "duplicate work-unit binding",
        ):
            _validate_work_unit_binding_collisions(
                [
                    SimpleNamespace(work_unit_binding=direction),
                    SimpleNamespace(work_unit_binding=direction),
                ]
            )

    def test_work_unit_binding_schema_rejects_unready_identity_material(self) -> None:
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "evidence_work_unit_binding.schema.json").read_text()
        )
        waiting = derive_evidence_work_unit_binding(
            request=EvidenceLaneProjectionRequest(
                task_id="unbound-work-unit",
                research_question_graph_id=GRAPH_ID,
                research_question_node_id=QUESTION_NODE_ID,
            ),
            stage=EvidencePlanStage.CLAIM_DIRECTION,
            capability_id="pca.evidence.pubmed_claim_direction_screening",
            capability_version="0.1.0",
        ).to_dict()
        waiting["work_unit_binding_id"] = "work_unit_binding_1111111111111111"
        waiting["identity_sha256"] = "1" * 64
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(waiting, schema)

        legacy = derive_evidence_work_unit_binding(
            request=_complete_request(),
            stage=EvidencePlanStage.CLAIM_DIRECTION,
            capability_id="pca.evidence.pubmed_claim_direction_screening",
            capability_version="0.1.0",
        ).to_dict()
        for label, changes in (
            (
                "binding_identity",
                {
                    "claim_binding_workflow_id": "claim_binding_1111111111111111",
                    "claim_binding_id": "claim_binding_result_1111111111111111",
                },
            ),
            ("missing_claim", {"claim_id": None}),
        ):
            with self.subTest(label=label):
                candidate = json.loads(json.dumps(legacy))
                candidate.update(changes)
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(candidate, schema)

    def test_completion_import_candidate_rejects_foreign_identity_and_collisions(self) -> None:
        request = _complete_request()
        projector = EvidenceLaneProjector(self.root)
        search_stage, search_capability, search_version = EvidenceLaneProjector._STAGES[0]
        citation_stage, citation_capability, citation_version = EvidenceLaneProjector._STAGES[1]
        relevance_stage, relevance_capability, relevance_version = (
            EvidenceLaneProjector._STAGES[2]
        )
        search_binding = derive_evidence_work_unit_binding(
            request=request,
            stage=search_stage,
            capability_id=search_capability,
            capability_version=search_version,
        )
        citation_binding = derive_evidence_work_unit_binding(
            request=request,
            stage=citation_stage,
            capability_id=citation_capability,
            capability_version=citation_version,
        )
        relevance_binding = derive_evidence_work_unit_binding(
            request=request,
            stage=relevance_stage,
            capability_id=relevance_capability,
            capability_version=relevance_version,
        )
        search_source = projector._verify_completion_import_terminal(
            request=request,
            stage=search_stage,
        )
        relevance_source = projector._verify_completion_import_terminal(
            request=request,
            stage=relevance_stage,
        )
        search_candidate = derive_evidence_completion_import_candidate(
            request=request,
            stage=search_stage,
            capability_id=search_capability,
            capability_version=search_version,
            binding=search_binding,
            evidence_node_status=EvidencePlanNodeStatus.COMPLETED,
            source_terminal=search_source,
        )
        relevance_candidate = derive_evidence_completion_import_candidate(
            request=request,
            stage=relevance_stage,
            capability_id=relevance_capability,
            capability_version=relevance_version,
            binding=relevance_binding,
            evidence_node_status=EvidencePlanNodeStatus.COMPLETED,
            source_terminal=relevance_source,
        )
        self.assertEqual(
            search_candidate.candidate_status,
            EvidenceCompletionImportCandidateStatus.SOURCE_PROVENANCE_NOT_READY,
        )
        self.assertEqual(
            relevance_candidate.candidate_status,
            EvidenceCompletionImportCandidateStatus.READY_FOR_DETERMINISTIC_CHECK,
        )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "foreign work-unit binding",
        ):
            derive_evidence_completion_import_candidate(
                request=request,
                stage=search_stage,
                capability_id=search_capability,
                capability_version=search_version,
                binding=citation_binding,
                evidence_node_status=EvidencePlanNodeStatus.COMPLETED,
                source_terminal=search_source,
            )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "lacks its exact completion-import source",
        ):
            derive_evidence_completion_import_candidate(
                request=request,
                stage=relevance_stage,
                capability_id=relevance_capability,
                capability_version=relevance_version,
                binding=relevance_binding,
                evidence_node_status=EvidencePlanNodeStatus.COMPLETED,
                source_terminal=replace(
                    relevance_source,
                    stage=EvidencePlanStage.SEARCH,
                ),
            )

        forged = replace(
            relevance_candidate,
            candidate_sha256="0" * 64,
        )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "candidate short-ID collision",
        ):
            _validate_completion_import_candidate_collisions(
                [
                    SimpleNamespace(completion_import_candidate=relevance_candidate),
                    SimpleNamespace(completion_import_candidate=forged),
                ]
            )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "duplicate completion-import candidate",
        ):
            _validate_completion_import_candidate_collisions(
                [
                    SimpleNamespace(completion_import_candidate=relevance_candidate),
                    SimpleNamespace(completion_import_candidate=relevance_candidate),
                ]
            )

    def test_completion_import_candidate_schema_rejects_false_authority(self) -> None:
        schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "evidence_completion_import_candidate.schema.json"
            ).read_text()
        )
        result = self._project_read_only(_complete_request())
        ready = result["nodes"][2]["completion_import_candidate"]
        source_gap = result["nodes"][0]["completion_import_candidate"]
        not_terminal = self._project_read_only(
            EvidenceLaneProjectionRequest(
                task_id="candidate-schema-unstarted",
                research_question_graph_id=GRAPH_ID,
                research_question_node_id=QUESTION_NODE_ID,
            )
        )["nodes"][0]["completion_import_candidate"]
        legacy = result["nodes"][3]["completion_import_candidate"]

        for payload in (ready, source_gap, not_terminal, legacy):
            jsonschema.validate(payload, schema)
        for label, source, changes in (
            (
                "ready_without_source",
                ready,
                {"source_terminal": None},
            ),
            (
                "not_terminal_with_candidate_id",
                not_terminal,
                {
                    "completion_import_candidate_id": (
                        "completion_import_candidate_1111111111111111"
                    ),
                    "candidate_sha256": "1" * 64,
                },
            ),
            (
                "legacy_runs_check",
                legacy,
                {"can_run_deterministic_check": True},
            ),
            (
                "claims_materialization",
                ready,
                {"can_materialize_work_node_completion": True},
            ),
            (
                "claims_dependent_release",
                ready,
                {"releases_dependents": True},
            ),
            (
                "cross_stage_source",
                ready,
                {
                    "source_terminal": {
                        **ready["source_terminal"],
                        "stage": "EVIDENCE_SEARCH",
                    }
                },
            ),
            (
                "artifact_bundle_with_event",
                source_gap,
                {
                    "source_terminal": {
                        **source_gap["source_terminal"],
                        "terminal_event_id": "event_1111111111111111",
                        "terminal_event_payload_sha256": "1" * 64,
                    }
                },
            ),
            (
                "workflow_terminal_without_event",
                ready,
                {
                    "source_terminal": {
                        **ready["source_terminal"],
                        "terminal_event_id": None,
                    }
                },
            ),
            (
                "artifact_bundle_forges_provenance",
                source_gap,
                {
                    "source_terminal": {
                        **source_gap["source_terminal"],
                        "question_binding_verified": True,
                        "capability_provenance_verified": True,
                    }
                },
            ),
            (
                "artifact_bundle_claims_ready",
                source_gap,
                {
                    "candidate_status": "READY_FOR_DETERMINISTIC_CHECK",
                    "completion_import_candidate_id": (
                        "completion_import_candidate_1111111111111111"
                    ),
                    "candidate_sha256": "1" * 64,
                    "candidate_ready": True,
                    "can_run_deterministic_check": True,
                },
            ),
        ):
            with self.subTest(label=label):
                candidate = json.loads(json.dumps(source))
                candidate.update(changes)
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(candidate, schema)

    def test_completion_import_terminal_uses_one_coherent_manifest_read(self) -> None:
        request = _complete_request()
        projector = EvidenceLaneProjector(self.root)
        with patch.object(
            projector,
            "_verified_manifest_bytes",
            wraps=projector._verified_manifest_bytes,
        ) as verified_read:
            source = projector._verify_completion_import_terminal(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
            )
        self.assertEqual(verified_read.call_count, 1)
        self.assertEqual(
            source.terminal_manifest["sha256"],
            source.terminal_event_payload_sha256,
        )

        manifest_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / str(request.relevance_workflow_id)
            / "final"
            / str(request.relevance_screening_id)
            / "relevance_screening_manifest.json"
        )
        changed = json.loads(manifest_path.read_text(encoding="utf-8"))
        changed["status"] = "BLOCKED"
        changed_bytes = (
            json.dumps(changed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        before = _tree_snapshot(self.root)
        with (
            patch.object(
                projector,
                "_verified_manifest_bytes",
                return_value=changed_bytes,
            ),
            self.assertRaisesRegex(
                EvidencePlanProjectionError,
                "changed after Store verification",
            ),
        ):
            projector._verify_completion_import_terminal(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
            )
        self.assertEqual(before, _tree_snapshot(self.root))

    def test_claim_binding_pause_review_and_ready_states_are_visible(self) -> None:
        workflow = PubMedExplicitClaimBindingWorkflow(runs_root=self.root)
        prepared = workflow.prepare(
            task_id=SOURCE_TASK,
            relevance_workflow_id="relevance_83c881c9853d071d",
            relevance_screening_id="screening_b2e727766c2160a8",
            attempt_label="projection-binding",
        )
        workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
        request = replace(
            _complete_request(),
            claim_binding_workflow_id=workflow_id,
            claim_binding_id=None,
            claim_id=None,
            target_claim=None,
            direction_workflow_id=None,
            direction_screening_id=None,
            appraisal_workflow_id=None,
            appraisal_id=None,
        )
        waiting_proposal = self._project_read_only(request)
        self.assertEqual(
            waiting_proposal["nodes"][3]["status"],
            "WAITING_FOR_MODEL_PROPOSAL",
        )

        pmids = [
            record["pmid"]
            for record in prepared["model_request"]["external_data"]["records"]
        ]
        proposal = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "model_provenance": MODEL_PROVENANCE,
            "claims": [
                {
                    "candidate_id": "candidate_01",
                    "target_claim": TARGET_CLAIM,
                    "scope_statement": "Human prostate cancer progression endpoints.",
                    "rationale": "The formulation is explicit and testable.",
                    "source_pmids": pmids,
                    "truth_status": "UNASSESSED",
                }
            ],
        }
        workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=workflow_id,
            explicit_claim_proposal=proposal,
        )
        waiting_review = self._project_read_only(request)
        self.assertEqual(
            waiting_review["nodes"][3]["status"],
            "WAITING_FOR_INDEPENDENT_REVIEW",
        )

        result = workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=workflow_id,
            explicit_claim_review={
                "schema_version": "1.0.0",
                "workflow_id": workflow_id,
                "independent_review": True,
                "model_provenance": MODEL_PROVENANCE,
                "claims": [
                    {
                        "candidate_id": "candidate_01",
                        "action": "AGREE",
                        "final_target_claim": TARGET_CLAIM,
                        "scope_statement": ("Human prostate cancer progression endpoints."),
                        "source_pmids": pmids,
                        "direction_screening_fit": True,
                        "rationale": "The formulation is suitable for direction screening.",
                        "truth_status": "UNASSESSED",
                    }
                ],
            },
        )
        manifest = result["explicit_claim_binding_manifest"]
        claim = manifest["claims"][0]
        foreign_request = replace(
            request,
            relevance_workflow_id="relevance_0000000000000000",
            relevance_screening_id="screening_0000000000000000",
            claim_binding_id=manifest["claim_binding_id"],
            claim_id=claim["claim_id"],
            target_claim=claim["target_claim"],
        )
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "does not belong to the requested evidence lane",
        ):
            # A full project() call would stop earlier on the intentionally absent
            # foreign Relevance terminal; this targets the pre-direction gate itself.
            EvidenceLaneProjector(self.root)._claim_direction_stage(
                request=foreign_request,
                upstream_status=EvidencePlanNodeStatus.COMPLETED,
            )
        ready = self._project_read_only(
            replace(
                request,
                claim_binding_id=manifest["claim_binding_id"],
                claim_id=claim["claim_id"],
                target_claim=claim["target_claim"],
            )
        )
        self.assertEqual(ready["nodes"][3]["status"], "READY")
        self.assertEqual(
            ready["nodes"][3]["authoritative_source"]["truth_status"],
            "UNASSESSED",
        )
        self.assertEqual(ready["work_unit_identity_contract"]["status"], "READY")
        self.assertEqual(ready["work_unit_identity_contract"]["ready_binding_count"], 5)
        direction_binding = ready["nodes"][3]["work_unit_binding"]
        appraisal_binding = ready["nodes"][4]["work_unit_binding"]
        self.assertEqual(direction_binding["binding_status"], "READY")
        self.assertEqual(direction_binding["scope_kind"], "EXPLICIT_CLAIM")
        self.assertEqual(direction_binding["claim_binding_workflow_id"], workflow_id)
        self.assertEqual(direction_binding["claim_binding_id"], manifest["claim_binding_id"])
        self.assertEqual(direction_binding["claim_id"], claim["claim_id"])
        self.assertEqual(appraisal_binding["claim_binding_workflow_id"], workflow_id)
        self.assertEqual(appraisal_binding["claim_binding_id"], manifest["claim_binding_id"])
        self.assertEqual(appraisal_binding["claim_id"], claim["claim_id"])
        self.assertNotEqual(
            direction_binding["work_unit_binding_id"],
            appraisal_binding["work_unit_binding_id"],
        )
        self.assertFalse(direction_binding["can_materialize_work_node"])
        direction_prepared = PubMedClaimDirectionWorkflow(runs_root=self.root).prepare(
            task_id=SOURCE_TASK,
            claim_binding_workflow_id=workflow_id,
            claim_binding_id=manifest["claim_binding_id"],
            claim_id=claim["claim_id"],
        )
        direction_workflow_id = direction_prepared["model_request"]["task_context"]["workflow_id"]
        in_flight = self._project_read_only(
            replace(
                request,
                claim_binding_id=manifest["claim_binding_id"],
                claim_id=claim["claim_id"],
                target_claim=claim["target_claim"],
                direction_workflow_id=direction_workflow_id,
            )
        )
        self.assertEqual(
            in_flight["nodes"][3]["status"],
            "WAITING_FOR_MODEL_PROPOSAL",
        )
        direction_context = direction_prepared["model_request"]["task_context"]
        direction_records = direction_prepared["model_request"]["external_data"]["records"]
        direction_workflow = PubMedClaimDirectionWorkflow(runs_root=self.root)
        direction_workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=direction_workflow_id,
            claim_direction_proposal={
                "schema_version": "1.0.0",
                "workflow_id": direction_workflow_id,
                "claim_id": direction_context["claim_id"],
                "model_provenance": MODEL_PROVENANCE,
                "records": [
                    {
                        "pmid": record["pmid"],
                        "direction": "SUPPORTS",
                        "rationale": "The abstract directly reports the claimed association.",
                        "evidence_spans": [record["abstract_text"][:200]],
                        "limitations": ["Abstract-only direction screening."],
                        "confidence": 0.8,
                    }
                    for record in direction_records
                ],
            },
        )
        direction_result = direction_workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=direction_workflow_id,
            scientific_review={
                "schema_version": "1.0.0",
                "workflow_id": direction_workflow_id,
                "claim_id": direction_context["claim_id"],
                "independent_review": True,
                "model_provenance": MODEL_PROVENANCE,
                "records": [
                    {
                        "pmid": record["pmid"],
                        "action": "AGREE",
                        "final_direction": "SUPPORTS",
                        "rationale": "The direction was independently checked.",
                        "evidence_spans": [],
                        "confidence": 0.85,
                    }
                    for record in direction_records
                ],
            },
        )
        direction_manifest = direction_result["claim_direction_manifest"]
        # This persisted workflow output is genuinely v1.2, not just a version-flag stub.
        self.assertEqual(direction_manifest["schema_version"], "1.2.0")
        for field in (
            "quantity_audited_count", "quantity_complete_count", "quantity_limited_count",
        ):
            self.assertIsInstance(direction_manifest[field], int)
        self.assertTrue(all(
            record["quantity_audit"] is not None for record in direction_manifest["records"]
        ))
        new_terminal_request = replace(
            request,
            claim_binding_id=manifest["claim_binding_id"],
            claim_id=claim["claim_id"],
            target_claim=claim["target_claim"],
            direction_workflow_id=direction_workflow_id,
            direction_screening_id=direction_manifest["direction_screening_id"],
        )
        new_terminal = self._project_read_only(new_terminal_request)
        self.assertTrue(new_terminal["nodes"][3]["authoritative_source"]["explicit_claim_bound"])
        for version in ("1.1.0", "1.2.0"):
            with self.subTest(manifest_version=version):
                versioned_manifest = replace(
                    ClaimDirectionManifest.from_dict(direction_manifest),
                    schema_version=version,
                )
                source = _manifest_source(EvidencePlanStage.CLAIM_DIRECTION, versioned_manifest)
                self.assertTrue(source["explicit_claim_bound"])
                self.assertEqual(source["claim_binding_workflow_id"], workflow_id)
                self.assertEqual(source["claim_binding_id"], manifest["claim_binding_id"])
                _verify_manifest_lineage(
                    new_terminal_request, EvidencePlanStage.CLAIM_DIRECTION, versioned_manifest,
                )
                with self.assertRaisesRegex(
                    EvidencePlanProjectionError, "does not bind the requested evidence lane",
                ):
                    _verify_manifest_lineage(
                        replace(
                            new_terminal_request,
                            claim_binding_id="claim_binding_result_" + "0" * 16,
                        ),
                        EvidencePlanStage.CLAIM_DIRECTION,
                        versioned_manifest,
                    )
        direction_candidate = new_terminal["nodes"][3]["completion_import_candidate"]
        self.assertEqual(
            direction_candidate["candidate_status"],
            "READY_FOR_DETERMINISTIC_CHECK",
        )
        self.assertTrue(direction_candidate["candidate_ready"])
        self.assertFalse(direction_candidate["can_materialize_work_node_completion"])

        appraisal_workflow = PubMedEvidenceAppraisalWorkflow(runs_root=self.root)
        appraisal_prepared = appraisal_workflow.prepare(
            task_id=SOURCE_TASK,
            direction_workflow_id=direction_workflow_id,
            direction_screening_id=direction_manifest["direction_screening_id"],
        )
        appraisal_context = appraisal_prepared["model_request"]["task_context"]
        prior_root = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / "appraisal_4d367a1464ee8176"
        )
        appraisal_proposal = json.loads(
            (prior_root / "evidence_appraisal_proposal.json").read_text(encoding="utf-8")
        )
        appraisal_proposal.update(
            {
                "workflow_id": appraisal_context["workflow_id"],
                "claim_id": appraisal_context["claim_id"],
            }
        )
        appraisal_workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=appraisal_context["workflow_id"],
            evidence_appraisal_proposal=appraisal_proposal,
        )
        appraisal_review = json.loads(
            (prior_root / "evidence_appraisal_scientific_review.json").read_text(
                encoding="utf-8"
            )
        )
        appraisal_review.update(
            {
                "workflow_id": appraisal_context["workflow_id"],
                "claim_id": appraisal_context["claim_id"],
            }
        )
        appraisal_result = appraisal_workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=appraisal_context["workflow_id"],
            scientific_review=appraisal_review,
        )
        appraisal_manifest = appraisal_result["evidence_appraisal_manifest"]
        fully_bound_request = replace(
            new_terminal_request,
            appraisal_workflow_id=appraisal_context["workflow_id"],
            appraisal_id=appraisal_manifest["appraisal_id"],
        )
        fully_bound = self._project_read_only(fully_bound_request)
        self.assertEqual(fully_bound["completion_import_contract"]["ready_candidate_count"], 3)
        self.assertEqual(
            [
                node["completion_import_candidate"]["candidate_status"]
                for node in fully_bound["nodes"]
            ],
            [
                "SOURCE_PROVENANCE_NOT_READY",
                "SOURCE_PROVENANCE_NOT_READY",
                "READY_FOR_DETERMINISTIC_CHECK",
                "READY_FOR_DETERMINISTIC_CHECK",
                "READY_FOR_DETERMINISTIC_CHECK",
            ],
        )
        for node in fully_bound["nodes"][2:]:
            source = node["completion_import_candidate"]["source_terminal"]
            self.assertEqual(
                source["terminal_manifest"]["sha256"],
                source["terminal_event_payload_sha256"],
            )
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())

        import_projector = EvidenceLaneProjector(self.root)
        with patch.object(
            import_projector,
            "_verified_manifest_bytes",
            wraps=import_projector._verified_manifest_bytes,
        ) as verified_direction_read:
            import_projector._verify_appraisal_import_lineage(fully_bound_request)
        self.assertEqual(verified_direction_read.call_count, 1)

        direction_manifest_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / direction_workflow_id
            / "final"
            / direction_manifest["direction_screening_id"]
            / "claim_direction_manifest.json"
        )
        changed_direction = json.loads(
            direction_manifest_path.read_text(encoding="utf-8")
        )
        changed_direction["status"] = "BLOCKED"
        changed_direction_bytes = (
            json.dumps(
                changed_direction,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        with (
            patch.object(
                import_projector,
                "_verified_manifest_bytes",
                return_value=changed_direction_bytes,
            ),
            self.assertRaisesRegex(
                EvidencePlanProjectionError,
                "changed after Store verification",
            ),
        ):
            import_projector._verify_appraisal_import_lineage(fully_bound_request)

        direction_event_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / direction_workflow_id
            / "events.jsonl"
        )
        original_direction_events = direction_event_path.read_text(encoding="utf-8")
        direction_events = list(
            RunEventStore(self.root).events(
                task_id=SOURCE_TASK,
                workflow_id=direction_workflow_id,
            )
        )
        changed_terminal = replace(
            direction_events[-1],
            event_id="",
            payload_sha256="0" * 64,
        )
        changed_terminal = replace(
            changed_terminal,
            event_id=_event_id(changed_terminal),
        )
        direction_event_path.write_text(
            "".join(
                json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
                for event in (*direction_events[:-1], changed_terminal)
            ),
            encoding="utf-8",
        )
        before_failed_import_check = _tree_snapshot(self.root)
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "does not uniquely bind",
        ):
            EvidenceLaneProjector(self.root)._verify_appraisal_import_lineage(
                fully_bound_request
            )
        self.assertEqual(before_failed_import_check, _tree_snapshot(self.root))
        direction_event_path.write_text(original_direction_events, encoding="utf-8")
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "lacks exact explicit-claim identity",
        ):
            self._project_read_only(
                replace(
                    new_terminal_request,
                    claim_binding_workflow_id=None,
                    claim_binding_id=None,
                )
            )

        alternative_workflow = PubMedExplicitClaimBindingWorkflow(runs_root=self.root)
        alternative_prepared = alternative_workflow.prepare(
            task_id=SOURCE_TASK,
            relevance_workflow_id="relevance_83c881c9853d071d",
            relevance_screening_id="screening_b2e727766c2160a8",
            attempt_label="projection-binding-alternative",
        )
        alternative_workflow_id = alternative_prepared["model_request"]["task_context"][
            "workflow_id"
        ]
        alternative_workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=alternative_workflow_id,
            explicit_claim_proposal={
                **proposal,
                "workflow_id": alternative_workflow_id,
            },
        )
        alternative_result = alternative_workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=alternative_workflow_id,
            explicit_claim_review={
                "schema_version": "1.0.0",
                "workflow_id": alternative_workflow_id,
                "independent_review": True,
                "model_provenance": MODEL_PROVENANCE,
                "claims": [
                    {
                        "candidate_id": "candidate_01",
                        "action": "AGREE",
                        "final_target_claim": TARGET_CLAIM,
                        "scope_statement": "Human prostate cancer progression endpoints.",
                        "source_pmids": pmids,
                        "direction_screening_fit": True,
                        "rationale": "The alternative binding was independently reviewed.",
                        "truth_status": "UNASSESSED",
                    }
                ],
            },
        )
        alternative_manifest = alternative_result["explicit_claim_binding_manifest"]
        alternative_claim = alternative_manifest["claims"][0]
        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "differs from its verified explicit claim",
        ):
            self._project_read_only(
                replace(
                    new_terminal_request,
                    claim_binding_workflow_id=alternative_workflow_id,
                    claim_binding_id=alternative_manifest["claim_binding_id"],
                    claim_id=alternative_claim["claim_id"],
                    target_claim=alternative_claim["target_claim"],
                )
            )
        with self.assertRaises(EvidencePlanProjectionError):
            self._project_read_only(
                replace(
                    request,
                    claim_binding_id="claim_binding_result_0000000000000000",
                    claim_id=claim["claim_id"],
                    target_claim=claim["target_claim"],
                    direction_workflow_id=direction_workflow_id,
                )
            )
        events_path = self.root / SOURCE_TASK / "workflows" / workflow_id / "events.jsonl"
        original_events = events_path.read_text(encoding="utf-8")
        event_lines = original_events.splitlines()
        terminal_event = json.loads(event_lines[-1])
        terminal_event["payload_sha256"] = "0" * 64
        event_lines[-1] = json.dumps(terminal_event, sort_keys=True, separators=(",", ":"))
        events_path.write_text("\n".join(event_lines) + "\n", encoding="utf-8")
        with self.assertRaises(EvidenceArtifactIntegrityError):
            self._project_read_only(new_terminal_request)
        events_path.write_text(original_events, encoding="utf-8")
        binding_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / workflow_id
            / "final"
            / manifest["claim_binding_id"]
            / "explicit_claim_binding_manifest.json"
        )
        binding_path.write_text("{}\n", encoding="utf-8")
        with self.assertRaises(EvidenceArtifactIntegrityError):
            self._project_read_only(new_terminal_request)

    def test_blocked_relevance_terminal_blocks_lane(self) -> None:
        task_id = "projection-relevance-blocked"
        store, evidence, citation = _verified_bundle(self.root, task_id=task_id)
        workflow = PubMedRelevanceWorkflow(evidence_store=store)
        prepared = _prepare(
            workflow,
            task_id=task_id,
            evidence=evidence,
            citation=citation,
        )
        workflow_id = prepared["run_state"]["workflow_id"]
        workflow.submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            relevance_proposal=_proposal(workflow_id),
        )
        final = workflow.finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=_review(
                workflow_id,
                action="BLOCK",
                final_decision=None,
            ),
        )
        manifest = final["relevance_screening_manifest"]
        result = self._project_read_only(
            EvidenceLaneProjectionRequest(
                task_id=task_id,
                research_question_graph_id="graph_fixture_1",
                research_question_node_id="node_fixture_1",
                evidence_manifest_id=evidence.manifest_id,
                citation_verification_id=citation.verification_id,
                relevance_workflow_id=workflow_id,
                relevance_screening_id=manifest["screening_id"],
            )
        )

        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["nodes"][2]["status"], "BLOCKED")
        self.assertEqual(
            result["nodes"][2]["completion_import_candidate"]["candidate_status"],
            "TERMINAL_NOT_IMPORTABLE",
        )
        self.assertEqual(
            result["nodes"][2]["completion_import_candidate"]["source_terminal"][
                "disposition"
            ],
            "BLOCKED",
        )
        self.assertEqual(
            result["next_action"],
            "RESOLVE_RELEVANCE_SCREENING_BLOCK",
        )

    def test_bound_direction_without_directional_output_is_not_importable(self) -> None:
        request = _bound_direction_request(
            self.root,
            attempt_label="completion-import-direction-empty",
            direction="DOES_NOT_ADDRESS",
        )
        projection = self._project_read_only(request)
        candidate = projection["nodes"][3]["completion_import_candidate"]

        self.assertEqual(projection["nodes"][3]["status"], "COMPLETED_NO_ELIGIBLE_OUTPUT")
        self.assertEqual(candidate["candidate_status"], "TERMINAL_NOT_IMPORTABLE")
        self.assertEqual(
            candidate["source_terminal"]["disposition"],
            "COMPLETED_NO_ELIGIBLE_OUTPUT",
        )
        self.assertIsNone(candidate["completion_import_candidate_id"])

    def test_bound_appraisal_without_ready_output_is_not_importable(self) -> None:
        direction_request = _bound_direction_request(
            self.root,
            attempt_label="completion-import-appraisal-empty",
            direction="SUPPORTS",
        )
        workflow = PubMedEvidenceAppraisalWorkflow(runs_root=self.root)
        prepared = workflow.prepare(
            task_id=SOURCE_TASK,
            direction_workflow_id=str(direction_request.direction_workflow_id),
            direction_screening_id=str(direction_request.direction_screening_id),
        )
        context = prepared["model_request"]["task_context"]
        prior_root = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / "appraisal_4d367a1464ee8176"
        )
        proposal = json.loads(
            (prior_root / "evidence_appraisal_proposal.json").read_text(encoding="utf-8")
        )
        proposal.update(
            {
                "workflow_id": context["workflow_id"],
                "claim_id": context["claim_id"],
            }
        )
        for proposal_record in proposal["records"]:
            proposal_record.update(
                {
                    "study_design": "NOT_ASSESSABLE",
                    "design_evidence_spans": [],
                    "reporting_signals": {
                        "sample_size_reported": False,
                        "effect_estimate_reported": False,
                        "uncertainty_interval_reported": False,
                        "sample_size_spans": [],
                        "effect_estimate_spans": [],
                        "uncertainty_interval_spans": [],
                    },
                }
            )
        workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=context["workflow_id"],
            evidence_appraisal_proposal=proposal,
        )
        review = json.loads(
            (prior_root / "evidence_appraisal_scientific_review.json").read_text(
                encoding="utf-8"
            )
        )
        review.update(
            {
                "workflow_id": context["workflow_id"],
                "claim_id": context["claim_id"],
            }
        )
        for review_record in review["records"]:
            review_record.update(
                {
                    "final_study_design": "NOT_ASSESSABLE",
                    "design_evidence_spans": [],
                    "sample_size_reported": False,
                    "effect_estimate_reported": False,
                    "uncertainty_interval_reported": False,
                    "sample_size_spans": [],
                    "effect_estimate_spans": [],
                    "uncertainty_interval_spans": [],
                }
            )
        result = workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=context["workflow_id"],
            scientific_review=review,
        )
        manifest = result["evidence_appraisal_manifest"]
        projection = self._project_read_only(
            replace(
                direction_request,
                appraisal_workflow_id=context["workflow_id"],
                appraisal_id=manifest["appraisal_id"],
            )
        )
        candidate = projection["nodes"][4]["completion_import_candidate"]

        self.assertEqual(projection["nodes"][4]["status"], "COMPLETED_NO_ELIGIBLE_OUTPUT")
        self.assertEqual(candidate["candidate_status"], "TERMINAL_NOT_IMPORTABLE")
        self.assertEqual(
            candidate["source_terminal"]["disposition"],
            "COMPLETED_NO_ELIGIBLE_OUTPUT",
        )
        self.assertIsNone(candidate["completion_import_candidate_id"])

    def test_approved_relevance_with_no_relevant_output_stops_lane(self) -> None:
        task_id = "projection-relevance-empty"
        store, evidence, citation = _verified_bundle(self.root, task_id=task_id)
        workflow = PubMedRelevanceWorkflow(evidence_store=store)
        prepared = _prepare(
            workflow,
            task_id=task_id,
            evidence=evidence,
            citation=citation,
        )
        workflow_id = prepared["run_state"]["workflow_id"]
        workflow.submit_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
            relevance_proposal=_proposal(workflow_id, decision="NOT_RELEVANT"),
        )
        final = workflow.finalize_review(
            task_id=task_id,
            workflow_id=workflow_id,
            scientific_review=_review(
                workflow_id,
                final_decision="NOT_RELEVANT",
            ),
        )
        manifest = final["relevance_screening_manifest"]
        result = self._project_read_only(
            EvidenceLaneProjectionRequest(
                task_id=task_id,
                research_question_graph_id="graph_fixture_1",
                research_question_node_id="node_fixture_1",
                evidence_manifest_id=evidence.manifest_id,
                citation_verification_id=citation.verification_id,
                relevance_workflow_id=workflow_id,
                relevance_screening_id=manifest["screening_id"],
            )
        )

        self.assertEqual(result["status"], "STOPPED_NO_ELIGIBLE_OUTPUT")
        self.assertEqual(
            result["nodes"][2]["status"],
            "COMPLETED_NO_ELIGIBLE_OUTPUT",
        )
        self.assertEqual(
            result["nodes"][2]["completion_import_candidate"]["candidate_status"],
            "TERMINAL_NOT_IMPORTABLE",
        )
        self.assertEqual(
            result["nodes"][2]["completion_import_candidate"]["source_terminal"][
                "disposition"
            ],
            "COMPLETED_NO_ELIGIBLE_OUTPUT",
        )

    def test_terminal_event_must_bind_verified_manifest_hash(self) -> None:
        request = _complete_request()
        event_store = RunEventStore(self.root)
        events = list(
            event_store.events(
                task_id=request.task_id,
                workflow_id=str(request.relevance_workflow_id),
            )
        )
        changed = replace(events[-1], event_id="", payload_sha256="0" * 64)
        changed = replace(changed, event_id=_event_id(changed))
        event_path = (
            self.root
            / request.task_id
            / "workflows"
            / str(request.relevance_workflow_id)
            / "events.jsonl"
        )
        payloads = [event.to_dict() for event in (*events[:-1], changed)]
        event_path.write_text(
            "".join(
                json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
                for payload in payloads
            ),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            EvidencePlanProjectionError,
            "does not uniquely bind",
        ):
            EvidenceLaneProjector(self.root).project(request)

    def _project_read_only(
        self,
        request: EvidenceLaneProjectionRequest,
    ) -> dict[str, object]:
        before = _tree_snapshot(self.root)
        result = EvidenceLaneProjector(self.root).project(request)
        self.assertEqual(before, _tree_snapshot(self.root))
        return result


def _complete_request() -> EvidenceLaneProjectionRequest:
    return EvidenceLaneProjectionRequest(
        task_id=SOURCE_TASK,
        research_question_graph_id=GRAPH_ID,
        research_question_node_id=QUESTION_NODE_ID,
        evidence_manifest_id="evidence_98a8e3a37f31ecd5",
        citation_verification_id="citation_e445f0779defcee6",
        relevance_workflow_id="relevance_83c881c9853d071d",
        relevance_screening_id="screening_b2e727766c2160a8",
        claim_id="claim_061258747469959c",
        target_claim=TARGET_CLAIM,
        direction_workflow_id="direction_aed6df281a8e2510",
        direction_screening_id="direction_screening_720a65e8f889d099",
        appraisal_workflow_id="appraisal_4d367a1464ee8176",
        appraisal_id="appraisal_result_431323bea4cf065e",
    )


def _bound_direction_request(
    root: Path,
    *,
    attempt_label: str,
    direction: str,
) -> EvidenceLaneProjectionRequest:
    binding_workflow = PubMedExplicitClaimBindingWorkflow(runs_root=root)
    prepared = binding_workflow.prepare(
        task_id=SOURCE_TASK,
        relevance_workflow_id="relevance_83c881c9853d071d",
        relevance_screening_id="screening_b2e727766c2160a8",
        attempt_label=attempt_label,
    )
    workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
    pmid = prepared["model_request"]["external_data"]["records"][0]["pmid"]
    binding_workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=workflow_id,
        explicit_claim_proposal={
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "model_provenance": MODEL_PROVENANCE,
            "claims": [
                {
                    "candidate_id": "candidate_01",
                    "target_claim": TARGET_CLAIM,
                    "scope_statement": "Human prostate cancer progression endpoints.",
                    "rationale": "The formulation is explicit and testable.",
                    "source_pmids": [pmid],
                    "truth_status": "UNASSESSED",
                }
            ],
        },
    )
    binding_result = binding_workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=workflow_id,
        explicit_claim_review={
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "independent_review": True,
            "model_provenance": MODEL_PROVENANCE,
            "claims": [
                {
                    "candidate_id": "candidate_01",
                    "action": "AGREE",
                    "final_target_claim": TARGET_CLAIM,
                    "scope_statement": "Human prostate cancer progression endpoints.",
                    "source_pmids": [pmid],
                    "direction_screening_fit": True,
                    "rationale": "The formulation is suitable for direction screening.",
                    "truth_status": "UNASSESSED",
                }
            ],
        },
    )
    binding_manifest = binding_result["explicit_claim_binding_manifest"]
    claim = binding_manifest["claims"][0]
    direction_workflow = PubMedClaimDirectionWorkflow(runs_root=root)
    direction_prepared = direction_workflow.prepare(
        task_id=SOURCE_TASK,
        claim_binding_workflow_id=workflow_id,
        claim_binding_id=binding_manifest["claim_binding_id"],
        claim_id=claim["claim_id"],
    )
    direction_context = direction_prepared["model_request"]["task_context"]
    records = direction_prepared["model_request"]["external_data"]["records"]
    directional = direction in {"SUPPORTS", "REFUTES", "MIXED"}
    direction_workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=direction_context["workflow_id"],
        claim_direction_proposal={
            "schema_version": "1.0.0",
            "workflow_id": direction_context["workflow_id"],
            "claim_id": direction_context["claim_id"],
            "model_provenance": MODEL_PROVENANCE,
            "records": [
                {
                    "pmid": record["pmid"],
                    "direction": direction,
                    "rationale": "The abstract direction was evaluated for this fixture.",
                    "evidence_spans": (
                        [record["abstract_text"][:200]] if directional else []
                    ),
                    "limitations": ["Abstract-only direction screening."],
                    "confidence": 0.8,
                }
                for record in records
            ],
        },
    )
    direction_result = direction_workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=direction_context["workflow_id"],
        scientific_review={
            "schema_version": "1.0.0",
            "workflow_id": direction_context["workflow_id"],
            "claim_id": direction_context["claim_id"],
            "independent_review": True,
            "model_provenance": MODEL_PROVENANCE,
            "records": [
                {
                    "pmid": record["pmid"],
                    "action": "AGREE",
                    "final_direction": direction,
                    "rationale": "The direction was independently checked.",
                    "evidence_spans": [],
                    "confidence": 0.85,
                }
                for record in records
            ],
        },
    )
    direction_manifest = direction_result["claim_direction_manifest"]
    return replace(
        _complete_request(),
        claim_binding_workflow_id=workflow_id,
        claim_binding_id=binding_manifest["claim_binding_id"],
        claim_id=claim["claim_id"],
        target_claim=claim["target_claim"],
        direction_workflow_id=direction_context["workflow_id"],
        direction_screening_id=direction_manifest["direction_screening_id"],
        appraisal_workflow_id=None,
        appraisal_id=None,
    )


def _tree_snapshot(root: Path) -> tuple[tuple[str, ...], str]:
    entries = tuple(sorted(path.relative_to(root).as_posix() for path in root.rglob("*")))
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return entries, digest.hexdigest()
