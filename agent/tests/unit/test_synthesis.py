from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.body_evidence import (
    BodyEvidenceAssemblyWorkflow,
)
from pca_research_agent.evidence.synthesis import (
    EvidenceSynthesisError,
    EvidenceSynthesisWorkflow,
    EvidenceSynthesisWorkflowStore,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_body_evidence import (
    _approved_adjudication,
    _assembly_proposal,
)
from tests.unit.test_body_evidence import (
    _researcher_decision as _body_decision,
)
from tests.unit.test_body_evidence import _review as _body_review

REVIEW_DIMENSIONS = [
    "SOURCE_ASSEMBLY_INTEGRITY",
    "INCLUDED_STUDY_SET",
    "EFFECT_TRANSFORMATION_ACCURACY",
    "MODEL_OUTPUT_AND_QC",
    "HETEROGENEITY_INTERPRETATION",
    "STRUCTURED_TABULATION_COMPLETENESS",
    "RISK_OF_BIAS_CONTEXT",
    "NO_SIGNIFICANCE_VOTE_COUNTING",
    "NO_PREMATURE_CERTAINTY_OR_CAUSAL_CLAIM",
    "CONCLUSION_BOUNDARY",
]


def _approved_body(
    workspace: Path,
    task_id: str,
) -> tuple[Path, dict[str, object]]:
    root, adjudication = _approved_adjudication(workspace, task_id)
    workflow = BodyEvidenceAssemblyWorkflow(root)
    prepared = workflow.prepare(
        task_id=task_id,
        adjudication_workflow_id=str(adjudication["workflow_id"]),
        adjudication_id=str(adjudication["adjudication_id"]),
    )
    proposal = _assembly_proposal(prepared)
    workflow.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        proposal=proposal,
    )
    workflow.finalize_scientific_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_body_review(prepared),
    )
    result = workflow.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_body_decision(prepared),
    )
    return root, result["body_evidence_assembly_manifest"]


def _interpretation(
    prepared: dict[str, object],
) -> dict[str, object]:
    packet = prepared["evidence_synthesis_packet"]
    assert isinstance(packet, dict)
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "interpreter_id": "interpreter-one",
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "mode": packet["synthesis_mode"],
        "included_pmids": packet["included_pmids"],
        "study_summaries": [
            {
                "pmid": record["pmid"],
                "statement": (
                    "The synthetic study result is retained without "
                    "pooling."
                ),
                "evidence_span_ids": record["evidence_span_ids"],
            }
            for record in packet["records"]
        ],
        "numeric_restatement": None,
        "cross_study_summary": (
            "One synthetic study is presented in a structured table; "
            "no cross-study pooled estimate is available."
        ),
        "conflict_assessment": "INSUFFICIENT_TO_ASSESS",
        "heterogeneity_interpretation": None,
        "risk_of_bias_context": (
            "The retained synthetic risk-of-bias judgement is displayed."
        ),
        "limitations": [
            "Only one synthetic engineering study is available."
        ],
        "pooled_effect_claimed": False,
        "significance_vote_counting_used": False,
        "primary_model_selected": False,
        "grade_certainty_language_used": False,
        "causal_conclusion_claimed": False,
        "final_applicability_judgement_claimed": False,
        "conclusion_boundary": (
            "This is not GRADE certainty or a causal conclusion."
        ),
        "classification_confidence": 0.8,
    }


def _review(
    prepared: dict[str, object],
    *,
    action: str = "AGREE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["evidence_synthesis_packet"]
    assert isinstance(packet, dict)
    judgement = (
        "PASS"
        if action == "AGREE"
        else ("BLOCK" if action == "BLOCK" else "CONCERN")
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "reviewer_id": "reviewer-one",
        "independent_review": True,
        "model_provenance": {
            "provider": "anthropic",
            "model": "claude",
            "mode": "PROVIDER_API",
            "reasoning_effort": "medium",
        },
        "action": action,
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": judgement,
                "rationale": "Synthetic independent synthesis review.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "replacement_interpretation": replacement,
        "rationale": "Synthetic independent review.",
        "classification_confidence": 0.9,
    }


def _decision(
    prepared: dict[str, object],
    *,
    action: str = "APPROVE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["evidence_synthesis_packet"]
    assert isinstance(packet, dict)
    confirmed = action in {"APPROVE", "REVISE"}
    statements = {
        "APPROVE": "I_CONFIRM_THIS_BODY_OF_EVIDENCE_SYNTHESIS",
        "REVISE": "I_REQUEST_SYNTHESIS_REVISION",
        "BLOCK": "I_BLOCK_THIS_BODY_OF_EVIDENCE_SYNTHESIS",
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "researcher_id": "researcher-one",
        "action": action,
        "confirmation_statement": statements[action],
        "confirmed_pmids": packet["included_pmids"] if confirmed else [],
        "confirmed_execution": confirmed,
        "confirmed_interpretation": confirmed,
        "confirmed_no_certainty_or_claimledger": confirmed,
        "replacement_interpretation": replacement,
        "rationale": "Synthetic researcher decision.",
    }


class EvidenceSynthesisWorkflowTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        EvidenceSynthesisWorkflow,
        dict[str, object],
        dict[str, object],
    ]:
        root, source = _approved_body(workspace, task_id)
        workflow = EvidenceSynthesisWorkflow(root)
        prepared = workflow.prepare(
            task_id=task_id,
            body_workflow_id=str(source["workflow_id"]),
            assembly_id=str(source["assembly_id"]),
        )
        return workflow, prepared, source

    def test_structured_chain_reaches_certainty_gate_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "synthesis-complete"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            execution_result = workflow.execute(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            execution = execution_result["evidence_synthesis_execution"]
            self.assertEqual(
                execution["engine_provenance"]["engine"],
                "DETERMINISTIC_TABULATION",
            )
            self.assertIsNone(execution["meta_analysis"])
            self.assertEqual(len(execution["structured_table"]), 1)

            interpretation = _interpretation(prepared)
            workflow.submit_interpretation(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                interpretation=interpretation,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared),
            )
            decision = _decision(prepared)
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )
            repeated = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )
            self.assertEqual(result, repeated)
            self.assertEqual(
                result["status"],
                "READY_FOR_CERTAINTY_ASSESSMENT",
            )
            manifest = result["evidence_synthesis_manifest"]
            self.assertTrue(manifest["body_of_evidence_synthesized"])
            self.assertTrue(manifest["structured_synthesis_completed"])
            self.assertTrue(
                manifest["can_proceed_to_certainty_assessment"]
            )
            for field in (
                "meta_analysis_executed",
                "applicability_assessed",
                "grade_certainty_assessed",
                "can_enter_claim_ledger",
            ):
                self.assertFalse(manifest[field])
            events = RunEventStore(workspace / "runs").events(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.BODY_EVIDENCE_ASSEMBLY_APPROVED,
                    RunStage.EVIDENCE_SYNTHESIS_EXECUTED,
                    RunStage.SYNTHESIS_INTERPRETATION_PROPOSED,
                    RunStage.SYNTHESIS_INTERPRETATION_CHECKED,
                    RunStage.SYNTHESIS_REVIEWED,
                    RunStage.RESEARCHER_SYNTHESIS_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = EvidenceSynthesisWorkflowStore(
                workspace / "runs"
            ).load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                synthesis_id=str(manifest["synthesis_id"]),
            )
            self.assertEqual(loaded, manifest)

    def test_interpretation_and_review_boundaries_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "synthesis-invalid"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            workflow.execute(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            cases = []
            bad_span = _interpretation(prepared)
            bad_span["study_summaries"][0]["evidence_span_ids"] = [
                "span_unknown"
            ]
            cases.append(bad_span)
            vote_count = _interpretation(prepared)
            vote_count["cross_study_summary"] = (
                "The majority of studies supported the result."
            )
            cases.append(vote_count)
            pooled = _interpretation(prepared)
            pooled["pooled_effect_claimed"] = True
            cases.append(pooled)
            for invalid in cases:
                with self.subTest(), self.assertRaises(
                    EvidenceSynthesisError
                ):
                    workflow.submit_interpretation(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                        interpretation=invalid,
                    )

            interpretation = _interpretation(prepared)
            workflow.submit_interpretation(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                interpretation=interpretation,
            )
            same_reviewer = _review(prepared)
            same_reviewer["reviewer_id"] = "interpreter-one"
            with self.assertRaises(EvidenceSynthesisError):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=same_reviewer,
                )

    def test_researcher_replacement_and_terminal_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "synthesis-revise"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            workflow.execute(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            interpretation = _interpretation(prepared)
            workflow.submit_interpretation(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                interpretation=interpretation,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared, action="BLOCK"),
            )
            replacement = deepcopy(interpretation)
            replacement["limitations"].append(
                "Researcher replacement is synthetic."
            )
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(
                    prepared,
                    action="REVISE",
                    replacement=replacement,
                ),
            )
            manifest = result["evidence_synthesis_manifest"]
            self.assertEqual(
                manifest["final_interpretation"],
                replacement,
            )
            interpretation_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / str(prepared["workflow_id"])
                / "evidence_synthesis_interpretation.json"
            )
            interpretation_path.write_text(
                json.dumps({"tampered": True}),
                encoding="utf-8",
            )
            with self.assertRaises(
                EvidenceArtifactIntegrityError
            ):
                EvidenceSynthesisWorkflowStore(
                    workspace / "runs"
                ).load_manifest(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    synthesis_id=str(manifest["synthesis_id"]),
                )


if __name__ == "__main__":
    unittest.main()
