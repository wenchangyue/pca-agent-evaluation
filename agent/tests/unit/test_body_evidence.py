from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.body_evidence import (
    BodyEvidenceAssemblyError,
    BodyEvidenceAssemblyWorkflow,
    BodyEvidenceWorkflowStore,
)
from pca_research_agent.evidence.domain_adjudication import (
    ROBINSEDomainAdjudicationWorkflow,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_domain_adjudication import (
    _decision as _adjudication_decision,
)
from tests.unit.test_domain_adjudication import (
    _proposal as _adjudication_proposal,
)
from tests.unit.test_domain_adjudication import _ready_domain_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGET_FIELDS = [
    "target_population",
    "exposure",
    "comparator",
    "outcome",
    "time_horizon",
    "effect_interpretation_threshold",
]
APPLICABILITY_DIMENSIONS = [
    "POPULATION",
    "EXPOSURE",
    "COMPARATOR",
    "OUTCOME",
    "TIME_HORIZON",
    "EFFECT_MEASURE",
]
REVIEW_DIMENSIONS = [
    "SOURCE_BATCH_COMPLETENESS",
    "SYNTHESIS_TARGET_ALIGNMENT",
    "EFFECT_EXTRACTION_ACCURACY",
    "NUMERIC_COHERENCE",
    "APPLICABILITY_MAPPING",
    "SYNTHESIS_METHOD_SUITABILITY",
    "NO_SIGNIFICANCE_VOTE_COUNTING",
    "CONCLUSION_BOUNDARY",
]


def _approved_adjudication(
    workspace: Path,
    task_id: str,
) -> tuple[Path, dict[str, object]]:
    (
        root,
        source_manifest,
        target_registry,
        domain_registry,
        adjudication_registry,
    ) = _ready_domain_bundle(workspace, task_id)
    workflow = ROBINSEDomainAdjudicationWorkflow(
        root,
        method_cache_root=workspace / "cache",
        adjudication_registry=adjudication_registry,
        domain_registry=domain_registry,
        dossier_target_registry=target_registry,
    )
    prepared = workflow.prepare(
        task_id=task_id,
        domain_workflow_id=str(source_manifest["workflow_id"]),
        draft_bundle_id=str(source_manifest["draft_bundle_id"]),
    )
    proposal = _adjudication_proposal(
        workflow,
        task_id=task_id,
        prepared=prepared,
    )
    workflow.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        proposal=proposal,
    )
    result = workflow.finalize_researcher_adjudication(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_adjudication_decision(prepared),
    )
    return root, result["domain_adjudication_manifest"]


def _assembly_proposal(
    prepared: dict[str, object],
    *,
    blocked: bool = False,
) -> dict[str, object]:
    packet = prepared["body_evidence_packet"]
    assert isinstance(packet, dict)
    records = []
    for source in packet["records"]:
        spans = source["confirmed_dossier_record"]["evidence_spans"]
        full_span = next(
            item for item in spans if item["source_type"] == "FULL_TEXT_SECTION"
        )
        if blocked:
            records.append(
                {
                    "pmid": source["pmid"],
                    "pmcid": source["pmcid"],
                    "status": "BLOCKED",
                    "blocking_reason": "Effect interval was not identified.",
                    "effect_measure": None,
                    "estimate": None,
                    "lower_ci": None,
                    "upper_ci": None,
                    "ci_level": None,
                    "sample_size": None,
                    "event_count": None,
                    "adjustment_status": None,
                    "adjusted_covariates": [],
                    "effect_direction": None,
                    "evidence_span_ids": [],
                    "applicability": [],
                    "quantitative_synthesis_eligibility": "UNRESOLVED",
                    "quantitative_exclusion_reason": (
                        "Effect interval was not identified."
                    ),
                    "narrative_inclusion": "EXCLUDE",
                    "rationale": "The source cannot yet be assembled.",
                    "limitations": ["Synthetic blocked fixture."],
                }
            )
            continue
        records.append(
            {
                "pmid": source["pmid"],
                "pmcid": source["pmcid"],
                "status": "COMPLETE",
                "blocking_reason": None,
                "effect_measure": "HR",
                "estimate": 1.5,
                "lower_ci": 1.1,
                "upper_ci": 2.1,
                "ci_level": 0.95,
                "sample_size": 100,
                "event_count": 20,
                "adjustment_status": "ADJUSTED",
                "adjusted_covariates": ["age"],
                "effect_direction": "HIGHER_EXPOSURE_HIGHER_OUTCOME",
                "evidence_span_ids": [full_span["span_id"]],
                "applicability": [
                    {
                        "dimension": dimension,
                        "judgement": "DIRECT",
                        "evidence_span_ids": [full_span["span_id"]],
                        "rationale": (
                            "Synthetic direct mapping for engineering tests."
                        ),
                    }
                    for dimension in APPLICABILITY_DIMENSIONS
                ],
                "quantitative_synthesis_eligibility": "ELIGIBLE",
                "quantitative_exclusion_reason": None,
                "narrative_inclusion": "INCLUDE",
                "rationale": (
                    "Synthetic source-linked extraction for engineering tests."
                ),
                "limitations": ["Values are synthetic engineering fixtures."],
            }
        )
    first_source = packet["records"][0]
    first_span = first_source["confirmed_dossier_record"]["evidence_spans"][0]
    target = {
        field: {
            "value": f"Synthetic {field}",
            "source": "CONFIRMED_STUDY_TARGETS",
            "evidence_refs": [
                {
                    "pmid": first_source["pmid"],
                    "span_id": first_span["span_id"],
                }
            ],
            "rationale": "Synthetic target field for engineering tests.",
        }
        for field in TARGET_FIELDS
    }
    included = [] if blocked else [item["pmid"] for item in records]
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "assembler_id": "assembler-one",
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "synthesis_target": target,
        "records": records,
        "synthesis_plan": {
            "mode": "NO_SYNTHESIS" if blocked else "STRUCTURED_TABULATION",
            "included_pmids": included,
            "planned_effect_measure": None,
            "heterogeneity_plan": None,
            "sensitivity_analyses": [],
            "no_significance_vote_counting": True,
            "rationale": (
                "Use structured tabulation because this fixture has one study."
                if not blocked
                else "No synthesis is possible while extraction is blocked."
            ),
            "conclusion_boundary": (
                "Do not infer a pooled effect or GRADE certainty."
            ),
        },
        "limitations": ["Synthetic engineering fixture."],
        "classification_confidence": 0.8,
    }


def _review(
    prepared: dict[str, object],
    *,
    action: str = "AGREE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["body_evidence_packet"]
    assert isinstance(packet, dict)
    status = "PASS" if action == "AGREE" else (
        "BLOCK" if action == "BLOCK" else "CONCERN"
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "reviewer_id": "reviewer-one",
        "model_provenance": {
            "provider": "anthropic",
            "model": "claude",
            "mode": "PROVIDER_API",
            "reasoning_effort": "medium",
        },
        "action": action,
        "dimension_reviews": [
            {
                "dimension_id": dimension,
                "status": status,
                "rationale": "Synthetic independent review.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "reviewed_pmids": [
            item["pmid"] for item in packet["records"]
        ],
        "replacement_proposal": replacement,
        "rationale": "Synthetic independent review for testing.",
    }


def _researcher_decision(
    prepared: dict[str, object],
    *,
    action: str = "APPROVE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["body_evidence_packet"]
    assert isinstance(packet, dict)
    confirmed = action in {"APPROVE", "REVISE"}
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "researcher_id": "researcher-one",
        "action": action,
        "confirmation_statement": (
            "I confirm the complete synthetic assembly."
        ),
        "reviewed_pmids": [
            item["pmid"] for item in packet["records"]
        ],
        "confirmed_synthesis_target": confirmed,
        "confirmed_effect_extractions": confirmed,
        "confirmed_applicability_mapping": confirmed,
        "confirmed_synthesis_plan": confirmed,
        "replacement_proposal": replacement,
        "rationale": "Synthetic researcher decision for testing.",
    }


class BodyEvidenceAssemblyWorkflowTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        BodyEvidenceAssemblyWorkflow,
        dict[str, object],
        dict[str, object],
    ]:
        root, source_manifest = _approved_adjudication(
            workspace,
            task_id,
        )
        workflow = BodyEvidenceAssemblyWorkflow(root)
        prepared = workflow.prepare(
            task_id=task_id,
            adjudication_workflow_id=str(
                source_manifest["workflow_id"]
            ),
            adjudication_id=str(source_manifest["adjudication_id"]),
        )
        return workflow, prepared, source_manifest

    def test_complete_chain_is_ready_but_not_synthesized_or_graded(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "body-complete"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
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
                scientific_review=_review(prepared),
            )
            decision = _researcher_decision(prepared)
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
            self.assertEqual(result["status"], "READY_FOR_SYNTHESIS")
            manifest = result["body_evidence_assembly_manifest"]
            for field in (
                "body_of_evidence_assembly_completed",
                "synthesis_target_confirmed",
                "structured_effect_extraction_completed",
                "applicability_mapping_completed",
                "synthesis_plan_confirmed",
                "risk_of_bias_assessed",
                "can_proceed_to_body_of_evidence_synthesis",
            ):
                self.assertTrue(manifest[field])
            for field in (
                "applicability_assessed",
                "grade_certainty_assessed",
                "body_of_evidence_synthesized",
                "can_proceed_to_certainty_assessment",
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
                    RunStage.DOMAIN_ADJUDICATION_APPROVED,
                    RunStage.BODY_EVIDENCE_ASSEMBLY_PROPOSED,
                    RunStage.BODY_EVIDENCE_ASSEMBLY_CHECKED,
                    RunStage.BODY_EVIDENCE_ASSEMBLY_REVIEWED,
                    RunStage.RESEARCHER_BODY_EVIDENCE_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = BodyEvidenceWorkflowStore(
                workspace / "runs"
            ).load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                assembly_id=str(manifest["assembly_id"]),
            )
            self.assertEqual(loaded, manifest)
            proposal_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / str(prepared["workflow_id"])
                / "body_evidence_assembly_proposal.json"
            )
            proposal_path.write_text(
                json.dumps({"tampered": True}),
                encoding="utf-8",
            )
            with self.assertRaises(EvidenceArtifactIntegrityError):
                BodyEvidenceWorkflowStore(
                    workspace / "runs"
                ).load_manifest(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    assembly_id=str(manifest["assembly_id"]),
                )

    def test_effect_applicability_and_synthesis_errors_fail_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "body-invalid"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            proposal = _assembly_proposal(prepared)
            cases: list[tuple[str, dict[str, object]]] = []

            missing_record = deepcopy(proposal)
            missing_record["records"] = []
            cases.append(("record", missing_record))

            unknown_span = deepcopy(proposal)
            unknown_span["records"][0]["evidence_span_ids"] = [
                "span_unknown"
            ]
            cases.append(("span", unknown_span))

            bad_interval = deepcopy(proposal)
            bad_interval["records"][0]["lower_ci"] = 2.0
            cases.append(("interval", bad_interval))

            bad_events = deepcopy(proposal)
            bad_events["records"][0]["event_count"] = 101
            cases.append(("Event count", bad_events))

            bad_direction = deepcopy(proposal)
            bad_direction["records"][0]["effect_direction"] = (
                "HIGHER_EXPOSURE_LOWER_OUTCOME"
            )
            cases.append(("direction", bad_direction))

            bad_correlation = deepcopy(proposal)
            bad_correlation["records"][0].update(
                {
                    "effect_measure": "CORRELATION",
                    "estimate": 1.5,
                    "lower_ci": 1.1,
                    "upper_ci": 2.1,
                }
            )
            bad_correlation["synthesis_plan"][
                "planned_effect_measure"
            ] = None
            cases.append(("Correlation", bad_correlation))

            missing_applicability = deepcopy(proposal)
            missing_applicability["records"][0]["applicability"] = (
                missing_applicability["records"][0]["applicability"][:-1]
            )
            cases.append(("Applicability", missing_applicability))
            proposal_schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "body_evidence_assembly_proposal.schema.json"
                ).read_text(encoding="utf-8")
            )
            proposal_validator = Draft202012Validator(proposal_schema)
            proposal_validator.validate(proposal)
            proposal_validator.validate(
                _assembly_proposal(prepared, blocked=True)
            )
            with self.assertRaises(ValidationError):
                proposal_validator.validate(missing_applicability)

            one_study_meta = deepcopy(proposal)
            one_study_meta["synthesis_plan"].update(
                {
                    "mode": "META_ANALYSIS_CANDIDATE",
                    "planned_effect_measure": "HR",
                    "heterogeneity_plan": "Estimate heterogeneity.",
                }
            )
            cases.append(("at least two", one_study_meta))

            for label, invalid in cases:
                with self.subTest(case=label), self.assertRaises(
                    BodyEvidenceAssemblyError
                ):
                    workflow.submit_proposal(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                        proposal=invalid,
                    )

    def test_review_and_researcher_sets_and_replacements_are_enforced(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "body-review"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            proposal = _assembly_proposal(prepared)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            incomplete_review = _review(prepared)
            incomplete_review["dimension_reviews"] = incomplete_review[
                "dimension_reviews"
            ][:-1]
            with self.assertRaises(BodyEvidenceAssemblyError):
                workflow.finalize_scientific_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=incomplete_review,
                )
            revised = deepcopy(proposal)
            revised["limitations"].append(
                "Independent reviewer replacement."
            )
            workflow.finalize_scientific_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(
                    prepared,
                    action="REVISE",
                    replacement=revised,
                ),
            )
            incomplete_decision = _researcher_decision(prepared)
            incomplete_decision["confirmed_synthesis_plan"] = False
            with self.assertRaises(BodyEvidenceAssemblyError):
                workflow.confirm_researcher_decision(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    researcher_decision=incomplete_decision,
                )
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_researcher_decision(prepared),
            )
            self.assertEqual(
                result["body_evidence_assembly_manifest"][
                    "final_proposal"
                ],
                revised,
            )

    def test_blocked_record_cannot_reach_ready_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "body-blocked"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            blocked = _assembly_proposal(prepared, blocked=True)
            submitted = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=blocked,
            )
            self.assertEqual(
                submitted["body_evidence_assembly_check"]["status"],
                "BLOCKED",
            )
            workflow.finalize_scientific_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(
                    prepared,
                    action="BLOCK",
                ),
            )
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_researcher_decision(
                    prepared,
                    action="BLOCK",
                ),
            )
            self.assertEqual(result["status"], "BLOCKED")
            self.assertFalse(
                result["body_evidence_assembly_manifest"][
                    "can_proceed_to_body_of_evidence_synthesis"
                ]
            )


if __name__ == "__main__":
    unittest.main()
