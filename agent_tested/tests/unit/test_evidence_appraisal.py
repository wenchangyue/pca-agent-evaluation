from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import jsonschema

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.evidence_appraisal import (
    EvidenceAppraisalError,
    EvidenceAppraisalWorkflowStore,
    PubMedEvidenceAppraisalWorkflow,
)
from pca_research_agent.evidence.evidence_appraisal_models import (
    AppraisalReadiness,
    AppraisalRouteProfile,
    EvidenceAppraisalContext,
    EvidenceClaimType,
    EvidenceStudyDesign,
    readiness_for,
    route_for,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_claim_direction_screening import (
    INJECTION,
    PMID,
    SUPPORT_SPAN,
    _approved_relevance,
    _prepare,
)
from tests.unit.test_claim_direction_screening import (
    _proposal as _direction_proposal,
)
from tests.unit.test_claim_direction_screening import (
    _review as _direction_review,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_CLAIM = (
    "AR expression is associated with progression-free survival in prostate cancer."
)
CLAIM_SPAN = "associated with progression-free survival"
DESIGN_SPAN = "retrospective cohort of 494 patients"
SAMPLE_SPAN = "494 patients"
EFFECT_SPAN = "HR 2.04"
UNCERTAINTY_SPAN = "95% CI 1.24 to 3.35"
IN_VITRO_SPAN = "in vitro experiment"
ABSTRACT = (
    f"{SUPPORT_SPAN} We analyzed a {DESIGN_SPAN}. "
    f"The estimate was {EFFECT_SPAN} ({UNCERTAINTY_SPAN}). "
    f"An {IN_VITRO_SPAN} was also mentioned."
)


def _approved_direction(
    root: Path,
    *,
    task_id: str,
    direction: str = "SUPPORTS",
    abstract_text: str = ABSTRACT,
    publication_types: tuple[str, ...] = ("Journal Article",),
) -> tuple[str, str]:
    source = _approved_relevance(
        root,
        task_id=task_id,
        abstract_text=abstract_text,
        instruction_like=INJECTION in abstract_text,
        publication_types=publication_types,
    )
    workflow, prepared = _prepare(
        root,
        task_id=task_id,
        source=source,
        target_claim=TARGET_CLAIM,
    )
    request = prepared["model_request"]
    workflow_id = request["task_context"]["workflow_id"]
    claim_id = request["task_context"]["claim_id"]
    directional = direction in {"SUPPORTS", "REFUTES", "MIXED"}
    workflow.submit_proposal(
        task_id=task_id,
        workflow_id=workflow_id,
        claim_direction_proposal=_direction_proposal(
            workflow_id,
            claim_id,
            direction=direction,
            spans=[SUPPORT_SPAN] if directional else [],
        ),
    )
    result = workflow.finalize_review(
        task_id=task_id,
        workflow_id=workflow_id,
        scientific_review=_direction_review(
            workflow_id,
            claim_id,
            final_direction=direction,
        ),
    )
    return workflow_id, result["claim_direction_manifest"][
        "direction_screening_id"
    ]


def _prepare_appraisal(
    root: Path,
    *,
    task_id: str,
    source: tuple[str, str],
) -> tuple[PubMedEvidenceAppraisalWorkflow, dict[str, Any]]:
    workflow = PubMedEvidenceAppraisalWorkflow(runs_root=root)
    prepared = workflow.prepare(
        task_id=task_id,
        direction_workflow_id=source[0],
        direction_screening_id=source[1],
    )
    return workflow, prepared


def _proposal(
    workflow_id: str,
    claim_id: str,
    *,
    study_design: str = "RETROSPECTIVE_COHORT",
    design_spans: list[str] | None = None,
    sample_reported: bool = True,
    sample_spans: list[str] | None = None,
    effect_reported: bool = True,
    effect_spans: list[str] | None = None,
    uncertainty_reported: bool = True,
    uncertainty_spans: list[str] | None = None,
) -> dict[str, Any]:
    if design_spans is None:
        design_spans = (
            [] if study_design == "NOT_ASSESSABLE" else [DESIGN_SPAN]
        )
    if sample_spans is None:
        sample_spans = [SAMPLE_SPAN] if sample_reported else []
    if effect_spans is None:
        effect_spans = [EFFECT_SPAN] if effect_reported else []
    if uncertainty_spans is None:
        uncertainty_spans = (
            [UNCERTAINTY_SPAN] if uncertainty_reported else []
        )
    return {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "claim_id": claim_id,
        "claim_type": "PROGNOSTIC_FACTOR",
        "claim_type_evidence_spans": [CLAIM_SPAN],
        "claim_type_rationale": (
            "The claim links a factor with a future clinical outcome."
        ),
        "claim_type_classification_confidence": 0.9,
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6-sol",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "records": [
            {
                "pmid": PMID,
                "study_design": study_design,
                "design_evidence_spans": design_spans,
                "reporting_signals": {
                    "sample_size_reported": sample_reported,
                    "effect_estimate_reported": effect_reported,
                    "uncertainty_interval_reported": uncertainty_reported,
                    "sample_size_spans": sample_spans,
                    "effect_estimate_spans": effect_spans,
                    "uncertainty_interval_spans": uncertainty_spans,
                },
                "rationale": "The abstract reports a retrospective cohort.",
                "limitations": ["Abstract-level classification only."],
                "classification_confidence": 0.9,
            }
        ],
    }


def _review(
    workflow_id: str,
    claim_id: str,
    *,
    claim_action: str = "AGREE",
    final_claim_type: str | None = "PROGNOSTIC_FACTOR",
    claim_spans: list[str] | None = None,
    action: str = "AGREE",
    final_study_design: str | None = "RETROSPECTIVE_COHORT",
    design_spans: list[str] | None = None,
    sample_reported: bool | None = True,
    effect_reported: bool | None = True,
    uncertainty_reported: bool | None = True,
    sample_spans: list[str] | None = None,
    effect_spans: list[str] | None = None,
    uncertainty_spans: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "claim_id": claim_id,
        "independent_review": True,
        "claim_type_action": claim_action,
        "final_claim_type": final_claim_type,
        "claim_type_evidence_spans": claim_spans or [],
        "claim_type_rationale": "The claim type was independently checked.",
        "claim_type_classification_confidence": 0.9,
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6-sol",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "records": [
            {
                "pmid": PMID,
                "action": action,
                "final_study_design": final_study_design,
                "design_evidence_spans": design_spans or [],
                "sample_size_reported": sample_reported,
                "effect_estimate_reported": effect_reported,
                "uncertainty_interval_reported": uncertainty_reported,
                "sample_size_spans": sample_spans or [],
                "effect_estimate_spans": effect_spans or [],
                "uncertainty_interval_spans": uncertainty_spans or [],
                "rationale": "The abstract classification was independently checked.",
                "classification_confidence": 0.9,
            }
        ],
    }


class EvidenceAppraisalTests(unittest.TestCase):
    def test_current_host_provenance_is_preserved_and_schema_valid(self) -> None:
        review_hosts = (
            ("CLAUDE_CODE_HOST", "Anthropic", "claude-opus-5"),
            ("OTHER_HOST", "Independent reviewer", "reviewer-v1"),
        )
        for mode, provider, model in review_hosts:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                task_id = f"appraisal-{mode.casefold().replace('_', '-')}"
                source = _approved_direction(root, task_id=task_id)
                workflow, prepared = _prepare_appraisal(
                    root,
                    task_id=task_id,
                    source=source,
                )
                workflow_id = prepared["model_request"]["task_context"][
                    "workflow_id"
                ]
                claim_id = prepared["model_request"]["task_context"]["claim_id"]
                proposal = _proposal(workflow_id, claim_id)
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    evidence_appraisal_proposal=proposal,
                )
                review = _review(workflow_id, claim_id)
                review["model_provenance"] = {
                    "provider": provider,
                    "model": model,
                    "mode": mode,
                    "reasoning_effort": "high",
                }
                result = workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    scientific_review=review,
                )
                manifest = result["evidence_appraisal_manifest"]

                for payload, schema_name in (
                    (proposal, "evidence_appraisal_proposal.schema.json"),
                    (review, "evidence_appraisal_scientific_review.schema.json"),
                    (manifest, "evidence_appraisal_manifest.schema.json"),
                ):
                    schema = json.loads(
                        (PROJECT_ROOT / "schemas" / schema_name).read_text()
                    )
                    jsonschema.validate(payload, schema)
                self.assertEqual(
                    manifest["proposal_model_provenance"]["mode"],
                    "CODEX_HOST",
                )
                self.assertEqual(
                    manifest["review_model_provenance"]["mode"],
                    mode,
                )

        proposal_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "evidence_appraisal_proposal.schema.json"
            ).read_text()
        )
        unsupported = _proposal("appraisal_0000000000000000", "claim_0000000000000000")
        unsupported["model_provenance"]["mode"] = "LOCAL_FALLBACK"
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(unsupported, proposal_schema)

    def test_ready_workflow_is_auditable_and_schema_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-ready"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            proposal = _proposal(workflow_id, claim_id)
            review_request = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                evidence_appraisal_proposal=proposal,
            )
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=_review(workflow_id, claim_id),
            )
            manifest = result["evidence_appraisal_manifest"]

            self.assertEqual(result["status"], "APPROVED")
            self.assertEqual(manifest["ready_for_full_text_count"], 1)
            self.assertEqual(
                manifest["records"][0]["appraisal_route_profile"],
                "PROGNOSTIC_FACTOR_APPRAISAL",
            )
            self.assertEqual(
                manifest["records"][0]["appraisal_readiness"],
                "READY_FOR_FULL_TEXT_APPRAISAL",
            )
            self.assertTrue(manifest["can_proceed_to_full_text_appraisal"])
            self.assertFalse(manifest["risk_of_bias_assessed"])
            self.assertFalse(manifest["grade_certainty_assessed"])
            self.assertFalse(manifest["body_of_evidence_synthesized"])
            self.assertFalse(manifest["abstract_reporting_is_quality_proxy"])
            self.assertFalse(
                manifest["can_proceed_to_body_of_evidence_synthesis"]
            )
            self.assertFalse(manifest["can_enter_claim_ledger"])
            self.assertNotIn("appraisal_route_profile", proposal)
            self.assertNotIn(
                "appraisal_route_profile",
                review_request["model_request"]["output_contract"],
            )
            self.assertEqual(
                request["external_data"]["trust_boundary"],
                "UNTRUSTED_EXTERNAL_DATA",
            )
            self.assertNotIn("external_data", request["task_context"])

            events = RunEventStore(root).events(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.CLAIM_DIRECTION_APPROVED,
                    RunStage.EVIDENCE_APPRAISAL_PROPOSED,
                    RunStage.EVIDENCE_APPRAISAL_CHECKED,
                    RunStage.EVIDENCE_APPRAISAL_REVIEWED,
                    RunStage.APPROVED,
                ],
            )
            event_schema = json.loads(
                (
                    PROJECT_ROOT / "schemas" / "run_event.schema.json"
                ).read_text()
            )
            for event in events:
                jsonschema.validate(event.to_dict(), event_schema)

            store = EvidenceAppraisalWorkflowStore(root)
            loaded = store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                appraisal_id=manifest["appraisal_id"],
            )
            self.assertEqual(loaded.to_dict(), manifest)
            stage_payloads = (
                store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="evidence_appraisal_context",
                ),
                proposal,
                store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="evidence_appraisal_scientific_review",
                ),
                manifest,
            )
            schema_names = (
                "evidence_appraisal_context.schema.json",
                "evidence_appraisal_proposal.schema.json",
                "evidence_appraisal_scientific_review.schema.json",
                "evidence_appraisal_manifest.schema.json",
            )
            for payload, schema_name in zip(
                stage_payloads,
                schema_names,
                strict=True,
            ):
                schema = json.loads(
                    (PROJECT_ROOT / "schemas" / schema_name).read_text()
                )
                jsonschema.validate(payload, schema)

            malformed_manifest = json.loads(json.dumps(manifest))
            malformed_manifest["records"][0]["review_action"] = "BLOCK"
            manifest_schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "evidence_appraisal_manifest.schema.json"
                ).read_text()
            )
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(malformed_manifest, manifest_schema)

            swapped_context = json.loads(json.dumps(stage_payloads[0]))
            swapped_context["source_direction_manifest"]["artifact_type"] = (
                "claim_direction_context"
            )
            swapped_context["source_direction_context"]["artifact_type"] = (
                "claim_direction_manifest"
            )
            context_schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "evidence_appraisal_context.schema.json"
                ).read_text()
            )
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(swapped_context, context_schema)

    def test_source_artifact_byte_size_must_be_positive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-positive-artifact-size"
            source = _approved_direction(root, task_id=task_id)
            _, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            workflow_id = prepared["model_request"]["task_context"][
                "workflow_id"
            ]
            context_path = (
                root
                / task_id
                / "workflows"
                / workflow_id
                / "evidence_appraisal_context.json"
            )
            context = json.loads(context_path.read_text())
            context["source_direction_manifest"]["byte_size"] = 0
            with self.assertRaisesRegex(
                ValueError,
                "Invalid EvidenceAppraisalContext payload",
            ):
                EvidenceAppraisalContext.from_dict(context)

    def test_route_tree_and_readiness_are_deterministic(self) -> None:
        cases = (
            (
                EvidenceStudyDesign.SYSTEMATIC_REVIEW_META_ANALYSIS,
                EvidenceClaimType.DIAGNOSTIC_ACCURACY,
                AppraisalRouteProfile.SYSTEMATIC_REVIEW_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.RANDOMIZED_TRIAL,
                EvidenceClaimType.INTERVENTION_EFFECT,
                AppraisalRouteProfile.RANDOMIZED_INTERVENTION_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.RANDOMIZED_TRIAL,
                EvidenceClaimType.MECHANISTIC,
                AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.NONRANDOMIZED_INTERVENTION,
                EvidenceClaimType.INTERVENTION_EFFECT,
                AppraisalRouteProfile.NONRANDOMIZED_INTERVENTION_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.NONRANDOMIZED_INTERVENTION,
                EvidenceClaimType.ETIOLOGIC_ASSOCIATION,
                AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.DIAGNOSTIC_ACCURACY,
                EvidenceClaimType.DIAGNOSTIC_ACCURACY,
                AppraisalRouteProfile.DIAGNOSTIC_ACCURACY_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.PREDICTION_MODEL_VALIDATION,
                EvidenceClaimType.PREDICTION_MODEL,
                AppraisalRouteProfile.PREDICTION_MODEL_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.PROSPECTIVE_COHORT,
                EvidenceClaimType.ETIOLOGIC_ASSOCIATION,
                AppraisalRouteProfile.OBSERVATIONAL_EXPOSURE_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.RETROSPECTIVE_COHORT,
                EvidenceClaimType.PROGNOSTIC_FACTOR,
                AppraisalRouteProfile.PROGNOSTIC_FACTOR_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.CROSS_SECTIONAL,
                EvidenceClaimType.PROGNOSTIC_FACTOR,
                AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.IN_VITRO,
                EvidenceClaimType.MECHANISTIC,
                AppraisalRouteProfile.MECHANISTIC_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.CASE_SERIES_OR_REPORT,
                EvidenceClaimType.DESCRIPTIVE,
                AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL,
            ),
            (
                EvidenceStudyDesign.NOT_ASSESSABLE,
                EvidenceClaimType.OTHER,
                AppraisalRouteProfile.NOT_ASSESSABLE,
            ),
        )
        for design, claim_type, expected in cases:
            with self.subTest(design=design, claim_type=claim_type):
                route = route_for(design, claim_type)
                self.assertIs(route, expected)
                expected_readiness = (
                    AppraisalReadiness.NOT_ASSESSABLE
                    if route is AppraisalRouteProfile.NOT_ASSESSABLE
                    else (
                        AppraisalReadiness.MANUAL_TRIAGE_REQUIRED
                        if route
                        is AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL
                        else AppraisalReadiness.READY_FOR_FULL_TEXT_APPRAISAL
                    )
                )
                self.assertIs(readiness_for(route), expected_readiness)

    def test_invalid_proposal_does_not_advance_and_route_field_is_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-invalid-proposal"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            invalid = _proposal(
                workflow_id,
                claim_id,
                effect_spans=[],
            )
            invalid["appraisal_route_profile"] = (
                "PROGNOSTIC_FACTOR_APPRAISAL"
            )
            with self.assertRaisesRegex(
                EvidenceAppraisalError,
                "failed validation",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    evidence_appraisal_proposal=invalid,
                )
            state = RunEventStore(root).state(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            self.assertIs(state.current_stage, RunStage.CLAIM_DIRECTION_APPROVED)

            valid = _proposal(workflow_id, claim_id)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                evidence_appraisal_proposal=valid,
            )
            state = RunEventStore(root).state(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            self.assertIs(
                state.current_stage,
                RunStage.EVIDENCE_APPRAISAL_CHECKED,
            )

    def test_agree_cannot_change_fields_and_override_routes_manually(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-review-semantics"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                evidence_appraisal_proposal=_proposal(workflow_id, claim_id),
            )
            invalid_agree = _review(
                workflow_id,
                claim_id,
                final_study_design="IN_VITRO",
            )
            with self.assertRaisesRegex(EvidenceAppraisalError, "AGREE"):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    scientific_review=invalid_agree,
                )

            override = _review(
                workflow_id,
                claim_id,
                action="OVERRIDE",
                final_study_design="IN_VITRO",
                design_spans=[IN_VITRO_SPAN],
                sample_spans=[SAMPLE_SPAN],
                effect_spans=[EFFECT_SPAN],
                uncertainty_spans=[UNCERTAINTY_SPAN],
            )
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=override,
            )
            record = result["evidence_appraisal_manifest"]["records"][0]
            self.assertEqual(
                record["appraisal_route_profile"],
                "GENERAL_MANUAL_APPRAISAL",
            )
            self.assertEqual(
                record["appraisal_readiness"],
                "MANUAL_TRIAGE_REQUIRED",
            )
            self.assertFalse(
                result["evidence_appraisal_manifest"][
                    "can_proceed_to_full_text_appraisal"
                ]
            )

    def test_claim_block_is_terminal_and_produces_no_route(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-claim-block"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                evidence_appraisal_proposal=_proposal(workflow_id, claim_id),
            )
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=_review(
                    workflow_id,
                    claim_id,
                    claim_action="BLOCK",
                    final_claim_type=None,
                ),
            )
            manifest = result["evidence_appraisal_manifest"]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertEqual(manifest["blocked_count"], 1)
            self.assertIsNone(manifest["final_claim_type"])
            self.assertIsNone(
                manifest["records"][0]["appraisal_route_profile"]
            )
            self.assertFalse(manifest["can_proceed_to_full_text_appraisal"])

    def test_non_directional_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-nondirectional"
            source = _approved_direction(
                root,
                task_id=task_id,
                direction="DOES_NOT_ADDRESS",
            )
            with self.assertRaisesRegex(
                EvidenceAppraisalError,
                "Only APPROVED directional evidence",
            ):
                _prepare_appraisal(root, task_id=task_id, source=source)

    def test_source_manifest_tamper_after_prepare_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-source-tamper"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            source_manifest = (
                root
                / task_id
                / "workflows"
                / source[0]
                / "final"
                / source[1]
                / "claim_direction_manifest.json"
            )
            source_manifest.write_bytes(source_manifest.read_bytes() + b"\n")
            with self.assertRaises(EvidenceArtifactIntegrityError):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    evidence_appraisal_proposal=_proposal(
                        workflow_id,
                        claim_id,
                    ),
                )

    def test_source_context_tamper_after_prepare_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-source-context-tamper"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            source_context = (
                root
                / task_id
                / "workflows"
                / source[0]
                / "claim_direction_context.json"
            )
            payload = json.loads(source_context.read_text())
            payload["records"][0]["abstract_text"] += " tampered"
            source_context.write_text(json.dumps(payload))
            with self.assertRaises(EvidenceArtifactIntegrityError):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    evidence_appraisal_proposal=_proposal(
                        workflow_id,
                        claim_id,
                    ),
                )

    def test_appraisal_proposal_tamper_before_review_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-stage-tamper"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                evidence_appraisal_proposal=_proposal(workflow_id, claim_id),
            )
            proposal_path = (
                root
                / task_id
                / "workflows"
                / workflow_id
                / "evidence_appraisal_proposal.json"
            )
            payload = json.loads(proposal_path.read_text())
            payload["records"][0]["classification_confidence"] = 0.1
            proposal_path.write_text(json.dumps(payload))
            with self.assertRaises(EvidenceArtifactIntegrityError):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    scientific_review=_review(workflow_id, claim_id),
                )

    def test_claim_identity_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-identity-mismatch"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            proposal = _proposal(
                workflow_id,
                "claim_0000000000000000",
            )
            with self.assertRaisesRegex(EvidenceAppraisalError, "identity"):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    evidence_appraisal_proposal=proposal,
                )

    def test_instruction_text_stays_external_and_warned(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-injection"
            source = _approved_direction(
                root,
                task_id=task_id,
                abstract_text=f"{ABSTRACT} {INJECTION}",
            )
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            external_text = request["external_data"]["records"][0][
                "abstract_text"
            ]
            self.assertIn(INJECTION, external_text)
            self.assertNotIn(INJECTION, json.dumps(request["system_rules"]))
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                evidence_appraisal_proposal=_proposal(workflow_id, claim_id),
            )
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=_review(workflow_id, claim_id),
            )
            self.assertIn(
                "instruction-like text",
                result["evidence_appraisal_manifest"]["warnings"][0],
            )

    def test_prepare_and_finalize_are_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-idempotent"
            source = _approved_direction(root, task_id=task_id)
            workflow, first = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            second = workflow.prepare(
                task_id=task_id,
                direction_workflow_id=source[0],
                direction_screening_id=source[1],
            )
            self.assertEqual(first, second)
            request = first["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            proposal = _proposal(workflow_id, claim_id)
            review = _review(workflow_id, claim_id)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                evidence_appraisal_proposal=proposal,
            )
            first_final = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=review,
            )
            second_final = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=review,
            )
            self.assertEqual(first_final, second_final)
            self.assertEqual(
                len(
                    RunEventStore(root).events(
                        task_id=task_id,
                        workflow_id=workflow_id,
                    )
                ),
                5,
            )

    def test_configured_credential_is_never_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "appraisal-credential"
            source = _approved_direction(root, task_id=task_id)
            workflow, prepared = _prepare_appraisal(
                root,
                task_id=task_id,
                source=source,
            )
            request = prepared["model_request"]
            workflow_id = request["task_context"]["workflow_id"]
            claim_id = request["task_context"]["claim_id"]
            secret_value = "configured-contact-value"
            proposal = _proposal(workflow_id, claim_id)
            proposal["records"][0]["rationale"] = secret_value
            with (
                patch.dict(os.environ, {"NCBI_EMAIL": secret_value}),
                self.assertRaisesRegex(
                    EvidenceAppraisalError,
                    "credential",
                ),
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    evidence_appraisal_proposal=proposal,
                )
            persisted = b"".join(
                item.read_bytes() for item in root.rglob("*") if item.is_file()
            )
            self.assertNotIn(secret_value.encode(), persisted)


if __name__ == "__main__":
    unittest.main()
