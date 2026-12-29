from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.appraisal_dossier import (
    AppraisalDossierError,
    AppraisalDossierWorkflowStore,
    AppraisalTargetDossierWorkflow,
)
from pca_research_agent.evidence.appraisal_targets import (
    AppraisalTargetContractRegistry,
)
from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_full_text import (
    PMID,
    FakePMCAdapter,
    _approved_appraisal,
    _synthetic_article_pdf,
    _workflow,
)
from tests.unit.test_method_materials import (
    FAKE_PDF,
    _complete_full_text,
    _material_workflow,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _target_registry(directory: Path) -> AppraisalTargetContractRegistry:
    payload = json.loads(
        (PROJECT_ROOT / "registry" / "appraisal_targets" / "robins_e_2024.json").read_text(
            encoding="utf-8"
        )
    )
    payload["supported_material_sha256"] = hashlib.sha256(FAKE_PDF).hexdigest()
    directory.mkdir()
    (directory / "robins_e_2024.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return AppraisalTargetContractRegistry(directory)


def _source(
    workspace: Path,
    *,
    task_id: str,
) -> tuple[Path, dict[str, object], AppraisalTargetContractRegistry]:
    root = workspace / "runs"
    full_text = _complete_full_text(root, task_id)
    material = _material_workflow(
        root,
        workspace / "cache",
    ).materialize(
        task_id=task_id,
        full_text_workflow_id=str(full_text["workflow_id"]),
        full_text_materialization_id=str(full_text["materialization_id"]),
    )["method_material_manifest"]
    return root, material, _target_registry(workspace / "targets")


def _selection(prepared: dict[str, object]) -> dict[str, object]:
    index = prepared["appraisal_section_index"]
    assert isinstance(index, dict)
    return {
        "schema_version": "1.0.0",
        "workflow_id": index["workflow_id"],
        "claim_id": index["claim_id"],
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "records": [
            {
                "pmid": record["pmid"],
                "selected_section_ids": [section["section_id"] for section in record["sections"]],
                "selection_rationale": ("Methods and results identify the analyzed result."),
            }
            for record in index["records"]
        ],
    }


def _proposal(
    context_result: dict[str, object],
) -> dict[str, object]:
    context = context_result["appraisal_dossier_context"]
    assert isinstance(context, dict)
    records = []
    for context_record in context["records"]:
        section = context_record["selected_sections"][0]
        full_quote = section["text"][:100]
        claim_quote = context["target_claim"][:100]
        full_span_id = f"span_full_{context_record['pmid']}"
        claim_span_id = f"span_claim_{context_record['pmid']}"
        result_field = {
            "source_status": "EXPLICIT_FULL_TEXT",
            "value": "Study-specific analyzed result",
            "evidence_span_ids": [full_span_id],
            "rationale": "The selected full-text section identifies the result.",
        }
        target_field = {
            "source_status": "SYNTHESIZED",
            "value": "Result-specific causal target",
            "evidence_span_ids": [full_span_id, claim_span_id],
            "rationale": ("The target combines the analyzed result with the review claim."),
        }
        records.append(
            {
                "pmid": context_record["pmid"],
                "pmcid": context_record["pmcid"],
                "method_id": context_record["method_id"],
                "method_version": context_record["method_version"],
                "target_contract_id": context_record["target_contract_id"],
                "target_contract_version": context_record["target_contract_version"],
                "evidence_spans": [
                    {
                        "span_id": full_span_id,
                        "source_type": "FULL_TEXT_SECTION",
                        "source_id": section["section_id"],
                        "start_char": 0,
                        "end_char": len(full_quote),
                        "quote": full_quote,
                        "quote_sha256": _sha256(full_quote),
                    },
                    {
                        "span_id": claim_span_id,
                        "source_type": "TARGET_CLAIM",
                        "source_id": context["claim_id"],
                        "start_char": 0,
                        "end_char": len(claim_quote),
                        "quote": claim_quote,
                        "quote_sha256": _sha256(claim_quote),
                    },
                ],
                "result_profile": {
                    field: deepcopy(result_field)
                    for field in (
                        "unique_result",
                        "result_location",
                        "outcome_analyzed",
                        "participants_analyzed",
                        "exposure_measure",
                        "exposure_time_handling",
                        "analysis_relationship",
                    )
                },
                "causal_effect_target": {
                    field: deepcopy(target_field)
                    for field in (
                        "target_population",
                        "causal_exposure",
                        "exposure_window",
                        "exposure_summary",
                        "target_outcome",
                        "target_contrast",
                    )
                },
                "limitations": ["Fixture text is sufficient for workflow testing only."],
                "classification_confidence": 0.8,
            }
        )
    return {
        "schema_version": "1.0.0",
        "workflow_id": context["workflow_id"],
        "claim_id": context["claim_id"],
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "records": records,
    }


def _review(proposal: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": proposal["workflow_id"],
        "claim_id": proposal["claim_id"],
        "independent_review": True,
        "model_provenance": {
            "provider": "anthropic",
            "model": "claude-verifier",
            "mode": "PROVIDER_API",
            "reasoning_effort": "high",
        },
        "records": [
            {
                "pmid": record["pmid"],
                "action": "AGREE",
                "override_record": None,
                "rationale": "All fields and exact evidence spans are coherent.",
                "classification_confidence": 0.9,
            }
            for record in proposal["records"]
        ],
    }


def _decision(proposal: dict[str, object]) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": proposal["workflow_id"],
        "claim_id": proposal["claim_id"],
        "researcher_id": "researcher-fixture",
        "action": "APPROVE",
        "confirmation_statement": "I_CONFIRM_THIS_APPRAISAL_TARGET",
        "rationale": "The result-specific target is suitable for appraisal.",
        "revised_records": [],
    }


class AppraisalTargetDossierWorkflowTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        AppraisalTargetDossierWorkflow,
        dict[str, object],
        dict[str, object],
        dict[str, object],
    ]:
        root, material, registry = _source(workspace, task_id=task_id)
        workflow = AppraisalTargetDossierWorkflow(
            root,
            target_registry=registry,
        )
        prepared = workflow.prepare(
            task_id=task_id,
            method_material_workflow_id=str(material["workflow_id"]),
            method_material_resolution_id=str(material["resolution_id"]),
        )
        context = workflow.materialize_context(
            task_id=task_id,
            workflow_id=str(prepared["workflow_id"]),
            section_selection=_selection(prepared),
        )
        proposal = _proposal(context)
        return workflow, prepared, context, proposal

    def test_complete_chain_is_auditable_and_requires_researcher(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-complete"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            workflow_id = str(prepared["workflow_id"])

            checked = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                appraisal_dossier_proposal=proposal,
            )
            self.assertEqual(
                checked["status"],
                "APPRAISAL_DOSSIER_SCIENTIFIC_REVIEW_REQUIRED",
            )
            reviewed = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=_review(proposal),
            )
            self.assertEqual(
                reviewed["status"],
                "APPRAISAL_TARGET_RESEARCHER_CONFIRMATION_REQUIRED",
            )
            result = workflow.confirm_target(
                task_id=task_id,
                workflow_id=workflow_id,
                researcher_decision=_decision(proposal),
            )
            repeated = workflow.confirm_target(
                task_id=task_id,
                workflow_id=workflow_id,
                researcher_decision=_decision(proposal),
            )

            self.assertEqual(result, repeated)
            manifest = result["appraisal_dossier_manifest"]
            self.assertEqual(result["status"], "APPROVED")
            self.assertTrue(manifest["assessment_target_confirmed"])
            self.assertTrue(manifest["can_proceed_to_method_specific_assessment"])
            self.assertEqual(manifest["complete_target_count"], 1)
            self.assertEqual(manifest["blocked_record_count"], 0)
            for field in (
                "risk_of_bias_assessed",
                "applicability_assessed",
                "grade_certainty_assessed",
                "body_of_evidence_synthesized",
                "human_domain_adjudication_completed",
                "can_enter_claim_ledger",
            ):
                self.assertFalse(manifest[field])
            events = RunEventStore(workspace / "runs").events(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.METHOD_MATERIALS_APPROVED,
                    RunStage.APPRAISAL_SECTIONS_SELECTED,
                    RunStage.APPRAISAL_DOSSIER_PROPOSED,
                    RunStage.APPRAISAL_DOSSIER_CHECKED,
                    RunStage.APPRAISAL_DOSSIER_REVIEWED,
                    RunStage.RESEARCHER_TARGET_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = AppraisalDossierWorkflowStore(workspace / "runs").load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                dossier_id=manifest["dossier_id"],
            )
            self.assertEqual(loaded, manifest)

    def test_user_provided_pdf_reaches_dossier_context_with_nullable_pmcid(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            root = workspace / "runs"
            input_root = workspace / "local-full-text"
            input_root.mkdir()
            task_id = "dossier-local-full-text"
            source = _approved_appraisal(root, task_id=task_id)
            pdf = _synthetic_article_pdf()
            (input_root / "article.pdf").write_bytes(pdf)
            full_text = _workflow(
                root,
                FakePMCAdapter(
                    id_record={"requested-id": PMID, "pmid": PMID},
                ),
                local_full_text_root=input_root,
            ).materialize(
                task_id=task_id,
                appraisal_workflow_id=source[0],
                appraisal_id=source[1],
                user_provided_full_text_inputs={
                    "schema_version": "1.0.0",
                    "rights_attestation": (
                        "RESEARCHER_CONFIRMS_LAWFUL_ACCESS_AND_LOCAL_PROCESSING_ONLY"
                    ),
                    "records": [
                        {
                            "pmid": PMID,
                            "relative_path": "article.pdf",
                            "sha256": hashlib.sha256(pdf).hexdigest(),
                            "source_kind": "INSTITUTIONAL_ACCESS",
                            "allow_local_processing": True,
                            "redistribution_allowed": False,
                        }
                    ],
                },
            )["full_text_method_manifest"]
            material = _material_workflow(
                root,
                workspace / "cache",
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(full_text["workflow_id"]),
                full_text_materialization_id=str(
                    full_text["materialization_id"]
                ),
            )["method_material_manifest"]
            workflow = AppraisalTargetDossierWorkflow(
                root,
                target_registry=_target_registry(workspace / "targets"),
            )
            prepared = workflow.prepare(
                task_id=task_id,
                method_material_workflow_id=str(material["workflow_id"]),
                method_material_resolution_id=str(material["resolution_id"]),
            )
            context = workflow.materialize_context(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                section_selection=_selection(prepared),
            )["appraisal_dossier_context"]

            self.assertIsNone(
                prepared["appraisal_section_index"]["records"][0]["pmcid"]
            )
            self.assertIsNone(context["records"][0]["pmcid"])
            self.assertEqual(
                prepared["appraisal_section_index"]["records"][0][
                    "section_snapshot_artifact"
                ]["artifact_type"],
                "user_provided_full_text_section_snapshot",
            )

    def test_wrong_exact_offset_fails_before_proposal_event(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-offset"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            proposal["records"][0]["evidence_spans"][0]["start_char"] = 1

            with self.assertRaisesRegex(AppraisalDossierError, "offset"):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    appraisal_dossier_proposal=proposal,
                )
            self.assertEqual(
                len(
                    RunEventStore(workspace / "runs").events(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                    )
                ),
                2,
            )

    def test_unknown_section_id_is_rejected_before_context_event(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-unknown-section"
            root, material, registry = _source(workspace, task_id=task_id)
            workflow = AppraisalTargetDossierWorkflow(
                root,
                target_registry=registry,
            )
            prepared = workflow.prepare(
                task_id=task_id,
                method_material_workflow_id=str(material["workflow_id"]),
                method_material_resolution_id=str(material["resolution_id"]),
            )
            selection = _selection(prepared)
            selection["records"][0]["selected_section_ids"] = ["section_0000000000000000"]

            with self.assertRaisesRegex(
                AppraisalDossierError,
                "Unknown section",
            ):
                workflow.materialize_context(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    section_selection=selection,
                )
            self.assertEqual(
                len(
                    RunEventStore(root).events(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                    )
                ),
                1,
            )

    def test_official_material_hash_drift_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-material-drift"
            root = workspace / "runs"
            full_text = _complete_full_text(root, task_id)
            material = _material_workflow(
                root,
                workspace / "cache",
            ).materialize(
                task_id=task_id,
                full_text_workflow_id=str(full_text["workflow_id"]),
                full_text_materialization_id=str(full_text["materialization_id"]),
            )["method_material_manifest"]

            with self.assertRaisesRegex(
                AppraisalDossierError,
                "target contracts",
            ):
                AppraisalTargetDossierWorkflow(root).prepare(
                    task_id=task_id,
                    method_material_workflow_id=str(material["workflow_id"]),
                    method_material_resolution_id=str(material["resolution_id"]),
                )
            self.assertEqual(
                list((root / task_id / "workflows").glob("dossier_*")),
                [],
            )

    def test_target_claim_cannot_support_result_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-result-source"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            proposal["records"][0]["result_profile"]["unique_result"]["evidence_span_ids"] = [
                proposal["records"][0]["evidence_spans"][1]["span_id"]
            ]

            with self.assertRaisesRegex(
                AppraisalDossierError,
                "Result-profile",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    appraisal_dossier_proposal=proposal,
                )

    def test_missing_required_field_blocks_after_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-incomplete"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            field = proposal["records"][0]["causal_effect_target"]["target_contrast"]
            field.update(
                {
                    "source_status": "NOT_IDENTIFIED",
                    "value": None,
                    "evidence_span_ids": [],
                    "rationale": "The target contrast was not identified.",
                }
            )
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                appraisal_dossier_proposal=proposal,
            )
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(proposal),
            )
            self.assertEqual(result["status"], "BLOCKED")
            self.assertFalse(
                result["appraisal_dossier_manifest"]["researcher_target_decision_recorded"]
            )

    def test_scientific_reviewer_can_override_or_block(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-review-override"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                appraisal_dossier_proposal=proposal,
            )
            review = _review(proposal)
            override = deepcopy(proposal["records"][0])
            override["result_profile"]["unique_result"]["value"] = (
                "Independently corrected result identity"
            )
            review["records"][0].update(
                {
                    "action": "OVERRIDE",
                    "override_record": override,
                    "rationale": "The unique result label needed correction.",
                }
            )
            reviewed = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=review,
            )
            self.assertEqual(
                reviewed["reviewed_records"][0]["result_profile"]["unique_result"]["value"],
                "Independently corrected result identity",
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-review-block"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                appraisal_dossier_proposal=proposal,
            )
            review = _review(proposal)
            review["records"][0].update(
                {
                    "action": "BLOCK",
                    "override_record": None,
                    "rationale": "The result identity remains scientifically ambiguous.",
                }
            )
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=review,
            )
            self.assertEqual(result["status"], "BLOCKED")
            self.assertEqual(
                result["appraisal_dossier_manifest"]["records"][0]["review_action"],
                "BLOCK",
            )

    def test_researcher_can_block_a_complete_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-researcher-block"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                appraisal_dossier_proposal=proposal,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=_review(proposal),
            )
            decision = _decision(proposal)
            decision.update(
                {
                    "action": "BLOCK",
                    "confirmation_statement": None,
                    "rationale": ("The researcher does not accept the causal target."),
                }
            )
            result = workflow.confirm_target(
                task_id=task_id,
                workflow_id=workflow_id,
                researcher_decision=decision,
            )
            manifest = result["appraisal_dossier_manifest"]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertTrue(manifest["researcher_target_decision_recorded"])
            self.assertFalse(manifest["assessment_target_confirmed"])
            self.assertEqual(
                manifest["records"][0]["researcher_action"],
                "BLOCK",
            )

    def test_stage_tampering_is_detected_before_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-stage-tamper"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                appraisal_dossier_proposal=proposal,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=_review(proposal),
            )
            context_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / workflow_id
                / "appraisal_dossier_context.json"
            )
            context_path.write_bytes(context_path.read_bytes() + b"\n")

            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "event does not bind",
            ):
                workflow.confirm_target(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    researcher_decision=_decision(proposal),
                )

    def test_researcher_can_revise_complete_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "dossier-revise"
            workflow, prepared, _, proposal = self._prepared(workspace, task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                appraisal_dossier_proposal=proposal,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                scientific_review=_review(proposal),
            )
            revised = deepcopy(proposal["records"])
            revised[0]["causal_effect_target"]["target_population"]["value"] = (
                "Researcher-confirmed target population"
            )
            decision = _decision(proposal)
            decision.update(
                {
                    "action": "REVISE",
                    "confirmation_statement": ("I_CONFIRM_THIS_REVISED_APPRAISAL_TARGET"),
                    "revised_records": revised,
                }
            )
            result = workflow.confirm_target(
                task_id=task_id,
                workflow_id=workflow_id,
                researcher_decision=decision,
            )
            final_value = result["appraisal_dossier_manifest"]["records"][0]["dossier_record"][
                "causal_effect_target"
            ]["target_population"]["value"]
            self.assertEqual(
                final_value,
                "Researcher-confirmed target population",
            )


if __name__ == "__main__":
    unittest.main()
