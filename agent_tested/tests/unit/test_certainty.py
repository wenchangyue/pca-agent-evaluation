from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.certainty import (
    EvidenceCertaintyError,
    EvidenceCertaintyWorkflow,
    EvidenceCertaintyWorkflowStore,
    _large_effect_eligibility,
    _validate_proposal,
)
from pca_research_agent.evidence.certainty_contracts import (
    validate_certainty_contract_snapshot,
)
from pca_research_agent.evidence.synthesis import (
    EvidenceSynthesisWorkflow,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_synthesis import (
    _approved_body,
)
from tests.unit.test_synthesis import (
    _decision as _synthesis_decision,
)
from tests.unit.test_synthesis import (
    _interpretation as _synthesis_interpretation,
)
from tests.unit.test_synthesis import _review as _synthesis_review

REVIEW_DIMENSIONS = [
    "SOURCE_SYNTHESIS_INTEGRITY",
    "OUTCOME_LEVEL_TARGET",
    "STARTING_CERTAINTY_POLICY",
    "RISK_OF_BIAS",
    "INCONSISTENCY",
    "INDIRECTNESS",
    "IMPRECISION",
    "PUBLICATION_BIAS",
    "UPGRADING_FACTORS",
    "FINAL_CERTAINTY_AND_BOUNDARY",
]


def _approved_synthesis(
    workspace: Path,
    task_id: str,
) -> tuple[Path, dict[str, object]]:
    root, source = _approved_body(workspace, task_id)
    workflow = EvidenceSynthesisWorkflow(root)
    prepared = workflow.prepare(
        task_id=task_id,
        body_workflow_id=str(source["workflow_id"]),
        assembly_id=str(source["assembly_id"]),
    )
    workflow.execute(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
    )
    workflow.submit_interpretation(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        interpretation=_synthesis_interpretation(prepared),
    )
    workflow.finalize_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_synthesis_review(prepared),
    )
    result = workflow.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_synthesis_decision(prepared),
    )
    return root, result["evidence_synthesis_manifest"]


def _proposal(prepared: dict[str, object]) -> dict[str, object]:
    packet = prepared["evidence_certainty_packet"]
    assert isinstance(packet, dict)
    downgrades = []
    for domain in [
        "RISK_OF_BIAS",
        "INCONSISTENCY",
        "INDIRECTNESS",
        "IMPRECISION",
        "PUBLICATION_BIAS",
    ]:
        item = {
            "domain": domain,
            "judgement": "NOT_SERIOUS",
            "downgrade": 0,
            "rationale": f"Synthetic {domain} judgement.",
            "evidence_pmids": packet["included_pmids"],
            "evidence_span_ids": [],
        }
        if domain == "RISK_OF_BIAS":
            item["observational_design_double_downgraded"] = False
        downgrades.append(item)
    upgrades = [
        {
            "factor": factor,
            "judgement": "NO_UPGRADE",
            "upgrade": 0,
            "rationale": f"Synthetic {factor} judgement.",
            "evidence_pmids": [],
            "evidence_span_ids": [],
        }
        for factor in [
            "LARGE_EFFECT",
            "DOSE_RESPONSE",
            "OPPOSING_PLAUSIBLE_CONFOUNDING",
        ]
    ]
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "assessor_id": "certainty-assessor-one",
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "assessment_target": packet["synthesis_target"],
        "included_pmids": packet["included_pmids"],
        "starting_certainty": "LOW",
        "starting_policy": (
            "OBSERVATIONAL_EXPOSURE_ROBINS_E_NOT_ROBINS_I"
        ),
        "effect_basis": {
            "basis": "STRUCTURED_EFFECT_RANGE",
            "rationale": (
                "The approved E2d1 result is an unpooled structured synthesis."
            ),
            "e2d1_primary_model_rewritten": False,
        },
        "decision_thresholds": {
            "status": "NOT_APPLICABLE_MIXED_OR_UNPOOLED",
            "rationale": (
                "No pooled interval exists for one natural-scale threshold."
            ),
        },
        "downgrade_assessments": downgrades,
        "upgrade_assessments": upgrades,
        "missing_evidence_acknowledgement": {
            "participant_overlap_unresolved_acknowledged": True,
            "information_size_not_established_acknowledged": True,
            "systematic_search_limits_acknowledged": True,
            "publication_bias_test_not_performed_acknowledged": True,
            "absence_of_test_not_used_as_automatic_downgrade": True,
        },
        "final_certainty": "LOW",
        "calculation": {
            "starting_certainty": "LOW",
            "starting_score": 1,
            "total_downgrade": 0,
            "total_upgrade": 0,
            "final_score": 1,
            "final_certainty": "LOW",
        },
        "causal_conclusion_claimed": False,
        "clinical_recommendation_claimed": False,
        "claim_ledger_admission_claimed": False,
        "conclusion_boundary": (
            "Synthetic GRADE certainty only; no causal, clinical, or "
            "ClaimLedger conclusion."
        ),
        "classification_confidence": 0.8,
    }


def _review(
    prepared: dict[str, object],
    *,
    action: str = "AGREE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["evidence_certainty_packet"]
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
        "reviewer_id": "certainty-reviewer-one",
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
                "rationale": "Synthetic independent certainty review.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "replacement_proposal": replacement,
        "rationale": "Synthetic independent certainty review.",
        "classification_confidence": 0.9,
    }


def _decision(
    prepared: dict[str, object],
    *,
    action: str = "APPROVE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["evidence_certainty_packet"]
    assert isinstance(packet, dict)
    confirmed = action in {"APPROVE", "REVISE"}
    statements = {
        "APPROVE": "I_CONFIRM_THIS_GRADE_CERTAINTY_ASSESSMENT",
        "REVISE": "I_REQUEST_GRADE_CERTAINTY_REVISION",
        "BLOCK": "I_BLOCK_THIS_GRADE_CERTAINTY_ASSESSMENT",
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "researcher_id": "researcher-one",
        "action": action,
        "confirmation_statement": statements[action],
        "confirmed_pmids": packet["included_pmids"] if confirmed else [],
        "confirmed_assessment_target": confirmed,
        "confirmed_effect_basis": confirmed,
        "confirmed_decision_thresholds": confirmed,
        "confirmed_domain_judgements": confirmed,
        "confirmed_upgrade_factors": confirmed,
        "confirmed_final_certainty": confirmed,
        "confirmed_no_causal_or_clinical_claim": confirmed,
        "confirmed_claimledger_still_closed": confirmed,
        "replacement_proposal": replacement,
        "rationale": "Synthetic researcher certainty decision.",
    }


class EvidenceCertaintyWorkflowTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        EvidenceCertaintyWorkflow,
        dict[str, object],
        dict[str, object],
    ]:
        root, source = _approved_synthesis(workspace, task_id)
        workflow = EvidenceCertaintyWorkflow(root)
        prepared = workflow.prepare(
            task_id=task_id,
            synthesis_workflow_id=str(source["workflow_id"]),
            synthesis_id=str(source["synthesis_id"]),
        )
        return workflow, prepared, source

    def test_structured_chain_reaches_claim_admission_gate_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "certainty-complete"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            proposal = _proposal(prepared)
            checked = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            check = checked["evidence_certainty_check"]
            self.assertEqual(
                check["calculated_final_certainty"],
                "LOW",
            )
            self.assertEqual(
                check["effect_interval_facts"]["status"],
                "NOT_CALCULABLE_NO_POOLED_INTERVAL",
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
            self.assertEqual(result["status"], "CERTAINTY_ASSESSED")
            manifest = result["evidence_certainty_manifest"]
            self.assertTrue(manifest["applicability_assessed"])
            self.assertTrue(manifest["grade_certainty_assessed"])
            self.assertTrue(
                manifest["can_proceed_to_claim_ledger_admission"]
            )
            for field in (
                "can_enter_claim_ledger",
                "causal_conclusion_authorized",
                "clinical_recommendation_authorized",
            ):
                self.assertFalse(manifest[field])
            events = RunEventStore(workspace / "runs").events(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.EVIDENCE_SYNTHESIS_APPROVED,
                    RunStage.CERTAINTY_ASSESSMENT_PROPOSED,
                    RunStage.CERTAINTY_ASSESSMENT_CHECKED,
                    RunStage.CERTAINTY_ASSESSMENT_REVIEWED,
                    RunStage.RESEARCHER_CERTAINTY_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = EvidenceCertaintyWorkflowStore(
                workspace / "runs"
            ).load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                certainty_id=str(manifest["certainty_id"]),
            )
            self.assertEqual(loaded, manifest)

    def test_grade_boundaries_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "certainty-invalid"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            invalid_cases = []
            missing_domain = _proposal(prepared)
            missing_domain["downgrade_assessments"] = (
                missing_domain["downgrade_assessments"][:-1]
            )
            invalid_cases.append(missing_domain)
            double_downgrade = _proposal(prepared)
            double_downgrade["downgrade_assessments"][0][
                "observational_design_double_downgraded"
            ] = True
            invalid_cases.append(double_downgrade)
            missing_design_guard = _proposal(prepared)
            del missing_design_guard["downgrade_assessments"][0][
                "observational_design_double_downgraded"
            ]
            invalid_cases.append(missing_design_guard)
            unsafe_upgrade = _proposal(prepared)
            unsafe_upgrade["downgrade_assessments"][1].update(
                {"judgement": "SERIOUS", "downgrade": 1}
            )
            unsafe_upgrade["upgrade_assessments"][1].update(
                {"judgement": "UPGRADE_ONE", "upgrade": 1}
            )
            invalid_cases.append(unsafe_upgrade)
            bad_arithmetic = _proposal(prepared)
            bad_arithmetic["final_certainty"] = "HIGH"
            invalid_cases.append(bad_arithmetic)
            for invalid in invalid_cases:
                with self.subTest(), self.assertRaises(
                    EvidenceCertaintyError
                ):
                    workflow.submit_proposal(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                        proposal=invalid,
                    )

    def test_reviewer_independence_replacement_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "certainty-revise"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            proposal = _proposal(prepared)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            same_reviewer = _review(prepared)
            same_reviewer["reviewer_id"] = "certainty-assessor-one"
            with self.assertRaises(EvidenceCertaintyError):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=same_reviewer,
                )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared, action="BLOCK"),
            )
            replacement = deepcopy(proposal)
            replacement["conclusion_boundary"] += " Researcher revision."
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(
                    prepared,
                    action="REVISE",
                    replacement=replacement,
                ),
            )
            manifest = result["evidence_certainty_manifest"]
            self.assertEqual(manifest["final_proposal"], replacement)
            proposal_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / str(prepared["workflow_id"])
                / "evidence_certainty_proposal.json"
            )
            proposal_path.write_text(
                json.dumps({"tampered": True}),
                encoding="utf-8",
            )
            with self.assertRaises(EvidenceArtifactIntegrityError):
                EvidenceCertaintyWorkflowStore(
                    workspace / "runs"
                ).load_manifest(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    certainty_id=str(manifest["certainty_id"]),
                )

    def test_meta_thresholds_large_effect_and_imprecision_are_checked(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            workflow, prepared, _ = self._prepared(
                workspace,
                "certainty-meta-rules",
            )
            del workflow
            packet = deepcopy(prepared["evidence_certainty_packet"])
            packet["synthesis_mode"] = "META_ANALYSIS_CANDIDATE"
            packet["synthesis_execution"]["mode"] = (
                "META_ANALYSIS_CANDIDATE"
            )
            packet["synthesis_execution"]["effect_measure"] = "HR"
            packet["synthesis_execution"]["structured_table"] = None
            packet["synthesis_execution"]["meta_analysis"] = {
                "common_effect": {
                    "model": "COMMON_EFFECT_INVERSE_VARIANCE",
                    "estimate": 6.0,
                    "lower_ci": 5.1,
                    "upper_ci": 7.0,
                },
                "random_effects": {
                    "model": "RANDOM_EFFECTS_REML_KNHA",
                    "estimate": 5.8,
                    "lower_ci": 4.0,
                    "upper_ci": 8.0,
                },
            }
            proposal = _proposal(prepared)
            proposal["effect_basis"] = {
                "basis": "COMMON_EFFECT_INVERSE_VARIANCE",
                "effect_measure": "HR",
                "estimate": 6.0,
                "lower_ci": 5.1,
                "upper_ci": 7.0,
                "rationale": "Synthetic explicit common-effect basis.",
                "e2d1_primary_model_rewritten": False,
            }
            proposal["decision_thresholds"] = {
                "status": "DEFINED",
                "effect_measure": "HR",
                "scale": "NATURAL_EFFECT_SCALE",
                "lower_important_effect": 0.8,
                "null_value": 1.0,
                "upper_important_effect": 1.25,
                "rationale": "Synthetic researcher-defined thresholds.",
            }
            proposal["upgrade_assessments"][0].update(
                {
                    "judgement": "UPGRADE_TWO",
                    "upgrade": 2,
                    "evidence_pmids": packet["included_pmids"],
                }
            )
            proposal["final_certainty"] = "HIGH"
            proposal["calculation"] = {
                "starting_certainty": "LOW",
                "starting_score": 1,
                "total_downgrade": 0,
                "total_upgrade": 2,
                "final_score": 3,
                "final_certainty": "HIGH",
            }
            contract = validate_certainty_contract_snapshot(
                packet["contract_snapshot"]
            )
            _validate_proposal(
                proposal,
                packet=packet,
                contract=contract,
            )
            self.assertEqual(
                _large_effect_eligibility(
                    proposal,
                    packet,
                    contract,
                )["maximum_upgrade"],
                2,
            )

            imprecise = deepcopy(proposal)
            imprecise["effect_basis"].update(
                {"lower_ci": 0.5, "upper_ci": 2.0}
            )
            imprecise["upgrade_assessments"][0].update(
                {
                    "judgement": "NO_UPGRADE",
                    "upgrade": 0,
                    "evidence_pmids": [],
                }
            )
            imprecise["final_certainty"] = "LOW"
            imprecise["calculation"].update(
                {
                    "total_upgrade": 0,
                    "final_score": 1,
                    "final_certainty": "LOW",
                }
            )
            with self.assertRaises(EvidenceCertaintyError):
                _validate_proposal(
                    imprecise,
                    packet=packet,
                    contract=contract,
                )


if __name__ == "__main__":
    unittest.main()
