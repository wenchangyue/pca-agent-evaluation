from __future__ import annotations

import gc
import json
import os
import shutil
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jsonschema
import pytest

from pca_research_agent import mcp_server
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.evidence_plan_candidate import (
    EvidenceAwarePlanCandidateCompiler,
    EvidenceAwarePlanCandidateRequest,
    EvidenceCompletionDecisionReference,
)
from pca_research_agent.planning.evidence_plan_review import (
    DETERMINISTIC_CHECKS,
    REVIEW_DIMENSIONS,
    EvidencePlanScientificReviewError,
    EvidencePlanScientificReviewWorkflow,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidencePlanStage,
)
from tests.fixtures.legacy_evidence_registry import (
    legacy_evidence_registry,  # noqa: F401 -- registered by pytest for this module only
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.usefixtures("legacy_evidence_registry")
SOURCE_TASK = "tp53-pfs-evidence-replay-20260811"
DECOMPOSITION_ID = "decomposition_1b15124d0a16719d"
SPOP_CANDIDATE_ID = "evidence_plan_candidate_1b768f86de0c69d3"
SPOP_CANDIDATE_SHA256 = (
    "1b768f86de0c69d314ff68cda50282cc769093cdef41bba41fc8d9240a766974"
)
MCSPC_CANDIDATE_ID = "evidence_plan_candidate_d1dda269c9905787"
MCSPC_CANDIDATE_SHA256 = (
    "d1dda269c99057873ce22f37fa457615ddcde1e2270b24b0e6295cfd799cd8b0"
)


def _spop_request(*, decisions: bool = True) -> EvidenceAwarePlanCandidateRequest:
    lane = EvidenceLaneProjectionRequest(
        task_id=SOURCE_TASK,
        research_question_graph_id="rqg_ba5cd8af2bac669e",
        research_question_node_id="single_gene_or_protein__evidence_landscape",
        evidence_manifest_id="evidence_b3143b132e532209",
        citation_verification_id="citation_fc8233372d9103f6",
        relevance_workflow_id="relevance_308f6cbae3615fc0",
        relevance_screening_id="screening_741ab53ab01867a1",
        claim_binding_workflow_id="claim_binding_36895fba3f62ead4",
        claim_binding_id="claim_binding_result_cacd01ac8a2f49e5",
        claim_id="claim_3d8b6ad2bd79803b",
        target_claim=(
            "In human SPOP-mutant prostate cancer, concurrent TP53 mutation is "
            "associated with shorter time to castration resistance than "
            "TP53-wild-type status."
        ),
        direction_workflow_id="direction_e6ee91479816baaf",
        direction_screening_id="direction_screening_fd9be32ddded2929",
        appraisal_workflow_id="appraisal_f921106296a5bf93",
        appraisal_id="appraisal_result_ac00255b5627a303",
    )
    references = (
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.SEARCH,
            "completion_import_check_674d6ab616e33bf7",
            "completion_import_decision_80abc0028527f9cb",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.CITATION,
            "completion_import_check_b42920bde25707f6",
            "completion_import_decision_faf370693032c7bd",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.RELEVANCE,
            "completion_import_check_07bef405e50b5173",
            "completion_import_decision_5d90fd2a6adcd8d0",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.CLAIM_DIRECTION,
            "completion_import_check_28ccfa932b99ae89",
            "completion_import_decision_0dad2af744cc21f6",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.APPRAISAL_READINESS,
            "completion_import_check_465b743da75237c6",
            "completion_import_decision_8aa64943886348f3",
        ),
    )
    return EvidenceAwarePlanCandidateRequest(
        decomposition_bundle_id=DECOMPOSITION_ID,
        evidence_lane=lane,
        decision_references=references if decisions else (),
    )


def _mcspc_request() -> EvidenceAwarePlanCandidateRequest:
    lane = EvidenceLaneProjectionRequest(
        task_id=SOURCE_TASK,
        research_question_graph_id="rqg_ba5cd8af2bac669e",
        research_question_node_id="single_gene_or_protein__evidence_landscape",
        evidence_manifest_id="evidence_b3143b132e532209",
        citation_verification_id="citation_fc8233372d9103f6",
        relevance_workflow_id="relevance_308f6cbae3615fc0",
        relevance_screening_id="screening_741ab53ab01867a1",
        claim_binding_workflow_id="claim_binding_36895fba3f62ead4",
        claim_binding_id="claim_binding_result_cacd01ac8a2f49e5",
        claim_id="claim_30f3ed1697a62d1a",
        target_claim=(
            "In human metastatic castration-sensitive prostate cancer, "
            "dominant-negative TP53 mutations are associated with shorter "
            "radiographic progression-free survival than TP53-wild-type status."
        ),
        direction_workflow_id="direction_c2eef63a42ff57c7",
        direction_screening_id="direction_screening_5a216474b732318f",
        appraisal_workflow_id="appraisal_62b30e06be143d7e",
        appraisal_id="appraisal_result_f30e89f762b12586",
    )
    references = (
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.SEARCH,
            "completion_import_check_674d6ab616e33bf7",
            "completion_import_decision_80abc0028527f9cb",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.CITATION,
            "completion_import_check_b42920bde25707f6",
            "completion_import_decision_faf370693032c7bd",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.RELEVANCE,
            "completion_import_check_07bef405e50b5173",
            "completion_import_decision_5d90fd2a6adcd8d0",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.CLAIM_DIRECTION,
            "completion_import_check_a032b709dca839ec",
            "completion_import_decision_f5674617cc47c171",
        ),
        EvidenceCompletionDecisionReference(
            EvidencePlanStage.APPRAISAL_READINESS,
            "completion_import_check_1efc69e3b40b87f8",
            "completion_import_decision_2012da3955f0e1e9",
        ),
    )
    return EvidenceAwarePlanCandidateRequest(
        decomposition_bundle_id=DECOMPOSITION_ID,
        evidence_lane=lane,
        decision_references=references,
    )


def _dimensions(
    work_node_ids: list[str],
    *,
    verdict: str = "PASS",
) -> list[dict[str, object]]:
    return [
        {
            "dimension": dimension,
            "verdict": verdict,
            "rationale": f"Assessed {dimension} against all exact candidate nodes.",
            "affected_work_node_ids": work_node_ids,
        }
        for dimension in REVIEW_DIMENSIONS
    ]


def _proposal(work_node_ids: list[str]) -> dict[str, object]:
    return {
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "overall_recommendation": "APPROVE",
        "summary": "The exact import candidate is coherent and remains bounded.",
        "dimension_assessments": _dimensions(work_node_ids),
        "critical_issues": [],
        "revision_instructions": [],
        "limitations": [
            "This review does not assess claim truth or full-text risk of bias."
        ],
        "confirms_scientific_claim_truth_not_assessed": True,
        "confirms_no_execution_or_persistence_authority": True,
    }


def _review(
    work_node_ids: list[str],
    *,
    overall: str = "APPROVE",
) -> dict[str, object]:
    verdict = "PASS" if overall == "APPROVE" else overall
    return {
        "reviewer_provenance": {
            "provider": "Anthropic",
            "model": "claude-opus-5",
            "mode": "CLAUDE_CODE_HOST",
            "reasoning_effort": "high",
        },
        "overall_verdict": overall,
        "review_summary": "Independent review completed across every fixed dimension.",
        "dimension_reviews": _dimensions(work_node_ids, verdict=verdict),
        "critical_issues": (
            ["A load-bearing scientific defect blocks this candidate."]
            if overall == "BLOCK"
            else []
        ),
        "revision_instructions": (
            ["Revise the affected candidate binding and submit a new candidate."]
            if overall == "REVISE"
            else []
        ),
        "independent_review": True,
        "proposal_reviewed": True,
    }


class EvidencePlanScientificReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        shutil.copytree(
            PROJECT_ROOT / "runs" / SOURCE_TASK,
            self.root / SOURCE_TASK,
            ignore=shutil.ignore_patterns(
                "evidence_plan_scientific_reviews",
                "plans",
                "plan_events",
                ".evidence_plan_scientific_reviews.lock",
            ),
        )
        self.request = _spop_request()
        self.workflow = EvidencePlanScientificReviewWorkflow(
            self.root,
            now=lambda: datetime(2026, 8, 11, 18, 0, tzinfo=UTC),
        )

    def tearDown(self) -> None:
        del self.workflow
        del self.request
        self._temporary.cleanup()
        gc.collect()

    def _checked(self):
        prepared = self.workflow.prepare(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
        )
        candidate = prepared["review_packet"]["candidate_snapshot"]
        work_node_ids = [
            node["work_node_candidate"]["work_node_id"]
            for node in candidate["nodes"]
        ]
        checked = self.workflow.check_proposal(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
            proposal_submission=_proposal(work_node_ids),
        )
        return prepared, checked, work_node_ids

    def test_current_registry_drift_remains_blocked(self) -> None:
        with pytest.MonkeyPatch.context() as context:
            context.chdir(PROJECT_ROOT)
            candidate = EvidenceAwarePlanCandidateCompiler(self.root).compile(
                _spop_request(decisions=False)
            )
        self.assertEqual(candidate["status"], "BLOCKED")
        self.assertIn(
            "SOURCE_PROVENANCE_NOT_READY",
            {
                node["completion_import_candidate_binding"]["candidate_status"]
                for node in candidate["nodes"]
            },
        )

    def test_host_and_mcp_surfaces_use_the_strict_candidate_payload(self) -> None:
        payload = {
            "decomposition_bundle_id": self.request.decomposition_bundle_id,
            "evidence_lane": asdict(self.request.evidence_lane),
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
                for reference in self.request.decision_references
            ],
        }
        with patch(
            "pca_research_agent.host_bridge._runs_root",
            return_value=self.root,
        ):
            prepared = CodexHostBridge.prepare_evidence_plan_scientific_review(
                payload,
                SPOP_CANDIDATE_ID,
                SPOP_CANDIDATE_SHA256,
            )
        self.assertEqual(
            prepared["status"],
            "PLAN_SCIENTIFIC_REVIEW_PROPOSAL_REQUIRED",
        )

        invalid = dict(payload)
        invalid["unknown"] = True
        with self.assertRaisesRegex(ValueError, "missing or unknown fields"):
            CodexHostBridge.prepare_evidence_plan_scientific_review(
                invalid,
                SPOP_CANDIDATE_ID,
                SPOP_CANDIDATE_SHA256,
            )

        self.assertTrue(
            {
                "prepare_evidence_plan_scientific_review",
                "submit_evidence_plan_scientific_review_proposal",
                "finalize_evidence_plan_scientific_review",
                "get_current_evidence_plan_scientific_review",
            }.issubset(mcp_server.mcp._tool_manager._tools)
        )

    def test_real_candidate_passes_three_stage_gate_without_plan_authority(self) -> None:
        prepared, checked, work_node_ids = self._checked()
        self.assertEqual(
            prepared["review_packet"]["review_dimensions"],
            list(REVIEW_DIMENSIONS),
        )
        self.assertEqual(
            checked["deterministic_check"]["checks"],
            list(DETERMINISTIC_CHECKS),
        )
        self.assertTrue(
            checked["deterministic_check"]["can_request_independent_review"]
        )
        self.assertEqual(
            set(
                checked["deterministic_check"]["authority_constraints"].values()
            ),
            {False},
        )

        result = self.workflow.finalize_review(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
            scientific_review_proposal=checked["scientific_review_proposal"],
            deterministic_check=checked["deterministic_check"],
            review_submission=_review(work_node_ids),
        )
        review = result["scientific_review"]
        self.assertEqual(
            review["status"],
            "RESEARCHER_PLAN_APPROVAL_GATE_NOT_IMPLEMENTED",
        )
        self.assertEqual(review["next_stage"], "IMPLEMENT_RESEARCHER_PLAN_APPROVAL_GATE")
        self.assertEqual(set(review["authority"].values()), {False})
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())
        self.assertFalse((self.root / SOURCE_TASK / "plan_events").exists())

        target = (
            self.root
            / SOURCE_TASK
            / "evidence_plan_scientific_reviews"
            / SPOP_CANDIDATE_ID
        )
        self.assertEqual(
            {item.name for item in target.iterdir()},
            {
                "evidence_plan_scientific_review_packet.json",
                "evidence_plan_scientific_review_proposal.json",
                "evidence_plan_scientific_review_check.json",
                "evidence_plan_scientific_review.json",
                "artifact_index.json",
            },
        )
        repeated = self.workflow.finalize_review(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
            scientific_review_proposal=checked["scientific_review_proposal"],
            deterministic_check=checked["deterministic_check"],
            review_submission=_review(work_node_ids),
        )
        self.assertEqual(result, repeated)

        schema_pairs = (
            ("evidence_plan_scientific_review_packet.schema.json", result["review_packet"]),
            ("evidence_plan_scientific_review_proposal.schema.json", result["scientific_review_proposal"]),
            ("evidence_plan_scientific_review_check.schema.json", result["deterministic_check"]),
            ("evidence_plan_scientific_review.schema.json", review),
            ("evidence_plan_scientific_review_artifact_index.schema.json", result["artifact_index"]),
        )
        for schema_name, payload in schema_pairs:
            with self.subTest(schema=schema_name):
                schema = json.loads(
                    (PROJECT_ROOT / "schemas" / schema_name).read_text()
                )
                jsonschema.validate(payload, schema)

    def test_blocked_or_foreign_candidate_fails_without_review_writes(self) -> None:
        blocked_request = _spop_request(decisions=False)
        blocked = EvidenceAwarePlanCandidateCompiler(self.root).compile(
            blocked_request
        )
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "not ready",
        ):
            self.workflow.prepare(
                request=blocked_request,
                evidence_aware_plan_candidate_id=blocked[
                    "evidence_aware_plan_candidate_id"
                ],
                candidate_sha256=blocked["candidate_sha256"],
            )
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "differs from current source replay",
        ):
            self.workflow.prepare(
                request=self.request,
                evidence_aware_plan_candidate_id=(
                    "evidence_plan_candidate_0000000000000000"
                ),
                candidate_sha256="0" * 64,
            )
        self.assertFalse(
            (self.root / SOURCE_TASK / "evidence_plan_scientific_reviews").exists()
        )
        self.assertFalse(
            (self.root / SOURCE_TASK / ".evidence_plan_scientific_reviews.lock").exists()
        )

    def test_second_real_mcspc_candidate_identity_is_pinned_and_review_ready(
        self,
    ) -> None:
        request = _mcspc_request()
        candidate = EvidenceAwarePlanCandidateCompiler(self.root).compile(request)
        self.assertEqual(candidate["evidence_aware_plan_candidate_id"], MCSPC_CANDIDATE_ID)
        self.assertEqual(candidate["candidate_sha256"], MCSPC_CANDIDATE_SHA256)
        self.assertEqual(candidate["status"], "READY_FOR_PLAN_SCIENTIFIC_REVIEW")
        prepared = self.workflow.prepare(
            request=request,
            evidence_aware_plan_candidate_id=MCSPC_CANDIDATE_ID,
            candidate_sha256=MCSPC_CANDIDATE_SHA256,
        )
        self.assertEqual(
            prepared["review_packet"]["candidate_snapshot"],
            candidate,
        )
        self.assertFalse(
            (self.root / SOURCE_TASK / "evidence_plan_scientific_reviews").exists()
        )

    def test_proposal_must_cover_all_nodes_and_keep_verdict_consistent(self) -> None:
        prepared = self.workflow.prepare(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
        )
        work_node_ids = [
            node["work_node_candidate"]["work_node_id"]
            for node in prepared["review_packet"]["candidate_snapshot"]["nodes"]
        ]
        uncovered = _proposal(work_node_ids)
        for item in uncovered["dimension_assessments"]:
            item["affected_work_node_ids"] = work_node_ids[:-1]
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "cover all five WorkNodes",
        ):
            self.workflow.check_proposal(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                proposal_submission=uncovered,
            )

        inconsistent = _proposal(work_node_ids)
        inconsistent["dimension_assessments"][0]["verdict"] = "REVISE"
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "APPROVE proposal requires all PASS",
        ):
            self.workflow.check_proposal(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                proposal_submission=inconsistent,
            )

        unknown = _proposal(work_node_ids)
        unknown["dimension_assessments"][0]["affected_work_node_ids"] = [
            "work_0000000000000000"
        ]
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "unknown WorkNode",
        ):
            self.workflow.check_proposal(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                proposal_submission=unknown,
            )

        empty_dimension = _proposal(work_node_ids)
        empty_dimension["dimension_assessments"][1]["affected_work_node_ids"] = []
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "at least one WorkNode",
        ):
            self.workflow.check_proposal(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                proposal_submission=empty_dimension,
            )

    def test_same_model_cannot_review_its_own_proposal(self) -> None:
        _, checked, work_node_ids = self._checked()
        provenances = (
            {
                "provider": "ＯｐｅｎＡＩ",
                "model": "ＧＰＴ－５．６",
                "mode": "CODEX_HOST",
                "reasoning_effort": "high",
            },
            {
                "provider": "Anthropic",
                "model": "gpt-5.6",
                "mode": "CODEX_HOST",
                "reasoning_effort": "high",
            },
            {
                "provider": "OpenAI",
                "model": "gpt-5.6",
                "mode": "PROVIDER_API",
                "reasoning_effort": "high",
            },
        )
        for provenance in provenances:
            with self.subTest(provenance=provenance):
                review = _review(work_node_ids)
                review["reviewer_provenance"] = provenance
                with self.assertRaisesRegex(
                    EvidencePlanScientificReviewError,
                    "must differ",
                ):
                    self.workflow.finalize_review(
                        request=self.request,
                        evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                        candidate_sha256=SPOP_CANDIDATE_SHA256,
                        scientific_review_proposal=checked[
                            "scientific_review_proposal"
                        ],
                        deterministic_check=checked["deterministic_check"],
                        review_submission=review,
                    )
        self.assertFalse(
            (self.root / SOURCE_TASK / "evidence_plan_scientific_reviews").exists()
        )

    def test_current_source_drift_invalidates_persisted_review(self) -> None:
        _, checked, work_node_ids = self._checked()
        result = self.workflow.finalize_review(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
            scientific_review_proposal=checked["scientific_review_proposal"],
            deterministic_check=checked["deterministic_check"],
            review_submission=_review(work_node_ids),
        )
        decision_path = (
            self.root
            / SOURCE_TASK
            / "completion_import_decisions"
            / "completion_import_check_465b743da75237c6"
            / "completion_import_researcher_decision.json"
        )
        decision_path.write_bytes(b" " + decision_path.read_bytes())
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "Cannot recompile current",
        ):
            self.workflow.load_current(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                evidence_plan_scientific_review_id=result["scientific_review"][
                    "evidence_plan_scientific_review_id"
                ],
            )

    def test_concurrency_is_idempotent_and_conflicting_final_review_is_rejected(self) -> None:
        _, checked, work_node_ids = self._checked()

        def persist(_: int):
            return EvidencePlanScientificReviewWorkflow(
                self.root,
                now=lambda: datetime(2026, 8, 11, 18, 0, tzinfo=UTC),
            ).finalize_review(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                scientific_review_proposal=checked["scientific_review_proposal"],
                deterministic_check=checked["deterministic_check"],
                review_submission=_review(work_node_ids),
            )

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = tuple(executor.map(persist, range(4)))
        self.assertEqual(
            {
                result["scientific_review"]["evidence_plan_scientific_review_id"]
                for result in results
            },
            {results[0]["scientific_review"]["evidence_plan_scientific_review_id"]},
        )

        conflicting = _review(work_node_ids)
        conflicting["review_summary"] = "A different final review of the same candidate."
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "already has a different final scientific review",
        ):
            self.workflow.finalize_review(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                scientific_review_proposal=checked["scientific_review_proposal"],
                deterministic_check=checked["deterministic_check"],
                review_submission=conflicting,
            )

    def test_revise_review_is_non_authoritative_and_requires_new_candidate(self) -> None:
        _, checked, work_node_ids = self._checked()
        result = self.workflow.finalize_review(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
            scientific_review_proposal=checked["scientific_review_proposal"],
            deterministic_check=checked["deterministic_check"],
            review_submission=_review(work_node_ids, overall="REVISE"),
        )
        review = result["scientific_review"]
        self.assertEqual(review["proposal_disposition"], "OVERRIDE")
        self.assertEqual(review["status"], "PLAN_CANDIDATE_REVISION_REQUIRED")
        self.assertEqual(review["next_stage"], "REBUILD_EVIDENCE_PLAN_CANDIDATE")
        self.assertEqual(set(review["authority"].values()), {False})

    def test_revise_cannot_carry_critical_issues(self) -> None:
        _, checked, work_node_ids = self._checked()
        review = _review(work_node_ids, overall="REVISE")
        review["critical_issues"] = ["This would be a blocking issue."]
        with self.assertRaisesRegex(
            EvidencePlanScientificReviewError,
            "no critical issues",
        ):
            self.workflow.finalize_review(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                scientific_review_proposal=checked["scientific_review_proposal"],
                deterministic_check=checked["deterministic_check"],
                review_submission=review,
            )

    def test_artifact_index_is_included_in_credential_scan(self) -> None:
        _, checked, work_node_ids = self._checked()
        with (
            patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "2026-08-11T18:00:00+00:00"},
            ),
            self.assertRaisesRegex(
                EvidencePlanScientificReviewError,
                "Artifact index contains sensitive content",
            ),
        ):
            self.workflow.finalize_review(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                scientific_review_proposal=checked["scientific_review_proposal"],
                deterministic_check=checked["deterministic_check"],
                review_submission=_review(work_node_ids),
            )
        self.assertFalse(
            (self.root / SOURCE_TASK / "evidence_plan_scientific_reviews").exists()
        )

    def test_bundle_replay_is_not_bound_to_writer_environment(self) -> None:
        _, checked, work_node_ids = self._checked()
        with patch.dict(
            os.environ,
            {
                "NCBI_EMAIL": "writer-only@example.invalid",
                "NCBI_API_KEY": "writer-only-ncbi-value",
                "OPENAI_API_KEY": "writer-only-openai-value",
            },
            clear=True,
        ):
            result = self.workflow.finalize_review(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                scientific_review_proposal=checked["scientific_review_proposal"],
                deterministic_check=checked["deterministic_check"],
                review_submission=_review(work_node_ids),
            )
        self.assertEqual(
            result["artifact_index"]["credential_scan"][
                "configured_value_variables_scanned"
            ],
            ["NCBI_API_KEY", "NCBI_EMAIL", "OPENAI_API_KEY"],
        )
        with patch.dict(os.environ, {}, clear=True):
            self.assertNotIn("NCBI_API_KEY", os.environ)
            recovered = self.workflow.load_current(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                evidence_plan_scientific_review_id=result["scientific_review"][
                    "evidence_plan_scientific_review_id"
                ],
            )
        self.assertEqual(recovered, result)


if __name__ == "__main__":
    unittest.main()
