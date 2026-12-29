from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.domain_adjudication import (
    DomainAdjudicationError,
    DomainAdjudicationWorkflowStore,
    ROBINSEDomainAdjudicationWorkflow,
)
from pca_research_agent.evidence.domain_adjudication_contracts import (
    DomainAdjudicationContractRegistry,
)
from pca_research_agent.evidence.domain_appraisal import (
    ROBINSEDomainAppraisalWorkflow,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_domain_appraisal import (
    _approved_dossier,
    _assessor_draft,
    _domain_selection,
)
from tests.unit.test_method_materials import FAKE_PDF

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOMAIN_IDS = [f"ROBINS_E_D{number}" for number in range(1, 8)]
SCOPE_IDS = [*DOMAIN_IDS, "ROBINS_E_OVERALL"]


def _adjudication_registry(
    directory: Path,
) -> DomainAdjudicationContractRegistry:
    payload = json.loads(
        (
            PROJECT_ROOT
            / "registry"
            / "domain_adjudication"
            / "robins_e_2024.json"
        ).read_text(encoding="utf-8")
    )
    payload["supported_material_sha256"] = hashlib.sha256(
        FAKE_PDF
    ).hexdigest()
    directory.mkdir()
    (directory / "robins_e_2024.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return DomainAdjudicationContractRegistry(directory)


def _ready_domain_bundle(
    workspace: Path,
    task_id: str,
    *,
    with_difference: bool = True,
) -> tuple[
    Path,
    dict[str, object],
    object,
    object,
    DomainAdjudicationContractRegistry,
]:
    root, dossier_manifest, target_registry, domain_registry = (
        _approved_dossier(workspace, task_id)
    )
    workflow = ROBINSEDomainAppraisalWorkflow(
        root,
        method_cache_root=workspace / "cache",
        domain_registry=domain_registry,
        dossier_target_registry=target_registry,
    )
    prepared = workflow.prepare(
        task_id=task_id,
        dossier_workflow_id=str(dossier_manifest["workflow_id"]),
        dossier_id=str(dossier_manifest["dossier_id"]),
    )
    context = workflow.materialize_context(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        section_selection=_domain_selection(prepared),
    )
    contract = json.loads(
        (
            workspace
            / "domain-contracts"
            / "robins_e_2024.json"
        ).read_text(encoding="utf-8")
    )
    first = _assessor_draft(
        workflow,
        task_id,
        context,
        contract,
        role="ASSESSOR_ONE",
        assessor_id="assessor-one",
        context_id="assessor-context-one",
    )
    workflow.submit_assessor_one(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        draft=first,
    )
    second = _assessor_draft(
        workflow,
        task_id,
        context,
        contract,
        role="ASSESSOR_TWO",
        assessor_id="assessor-two",
        context_id="assessor-context-two",
    )
    if with_difference:
        second["records"][0]["domains"][0][
            "signalling_responses"
        ][0]["response_code"] = "PY"
    result = workflow.submit_assessor_two(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        draft=second,
    )
    return (
        root,
        result["domain_appraisal_manifest"],
        target_registry,
        domain_registry,
        _adjudication_registry(
            workspace / "adjudication-contracts"
        ),
    )


def _proposal(
    workflow: ROBINSEDomainAdjudicationWorkflow,
    *,
    task_id: str,
    prepared: dict[str, object],
    adjudicator_id: str = "adjudicator-one",
    context_id: str = "adjudication-context-one",
) -> dict[str, object]:
    packet = prepared["domain_adjudication_packet"]
    assert isinstance(packet, dict)
    receipts = []
    for scope_id in SCOPE_IDS:
        result = workflow.read_method_context(
            task_id=task_id,
            workflow_id=str(packet["workflow_id"]),
            scope_id=scope_id,
            adjudicator_id=adjudicator_id,
            adjudication_context_id=context_id,
        )
        receipts.append(result["method_context_receipt"])
    records = []
    for packet_record in packet["records"]:
        terminal = packet_record["source_terminal_record"]
        first = terminal["assessor_one_record"]
        difference_paths = [
            item["field_path"]
            for item in terminal["comparison"]["differences"]
        ]
        confounders = [
            {
                "name": item["name"],
                "evidence_refs": [
                    {
                        "assessor_role": "ASSESSOR_ONE",
                        "span_id": span_id,
                    }
                    for span_id in item["evidence_span_ids"]
                ],
                "rationale": item["rationale"],
            }
            for item in first["preliminary_considerations"][
                "important_confounders"
            ]
        ]
        domains = []
        for source_domain in first["domains"]:
            has_domain_difference = any(
                path.startswith(
                    f"{source_domain['domain_id']}."
                )
                for path in difference_paths
            )
            domains.append(
                {
                    "domain_id": source_domain["domain_id"],
                    "resolution_basis": (
                        "SELECT_ASSESSOR_ONE"
                        if has_domain_difference
                        else "ASSESSORS_AGREE"
                    ),
                    "final_variant_id": source_domain["variant_id"],
                    "final_signalling_responses": [
                        {
                            "question_id": item["question_id"],
                            "response_code": item["response_code"],
                        }
                        for item in source_domain[
                            "signalling_responses"
                        ]
                    ],
                    "algorithm_suggested_risk": (
                        source_domain["algorithm_suggested_risk"]
                    ),
                    "algorithm_verification": (
                        "ADJUDICATOR_READ_FROM_OFFICIAL_MATERIAL"
                    ),
                    "runtime_algorithm_verified": False,
                    "final_risk": source_domain["proposed_risk"],
                    "algorithm_override": False,
                    "algorithm_override_rationale": None,
                    "final_predicted_direction": (
                        source_domain["predicted_direction"]
                    ),
                    "final_threatens_conclusions": (
                        source_domain["threatens_conclusions"]
                    ),
                    "retained_evidence_refs": [
                        {
                            "assessor_role": "ASSESSOR_ONE",
                            "span_id": span_id,
                        }
                        for span_id in source_domain[
                            "judgement_evidence_span_ids"
                        ]
                    ],
                    "rationale": (
                        "Final synthetic domain rationale for testing."
                    ),
                    "missing_information": (
                        source_domain["missing_information"]
                    ),
                    "classification_confidence": 0.8,
                }
            )
        records.append(
            {
                "pmid": packet_record["pmid"],
                "pmcid": packet_record["pmcid"],
                "method_id": packet_record["method_id"],
                "method_version": packet_record["method_version"],
                "status": "COMPLETE",
                "blocking_reason": None,
                "difference_resolutions": [
                    {
                        "field_path": path,
                        "resolution_basis": "SELECT_ASSESSOR_ONE",
                        "selected_assessor": "ASSESSOR_ONE",
                        "rationale": (
                            "The first draft retains the evidence-linked "
                            "synthetic response."
                        ),
                    }
                    for path in difference_paths
                ],
                "final_domain_1_variant": (
                    first["preliminary_considerations"][
                        "domain_1_variant"
                    ]
                ),
                "final_domain_2_variant": (
                    first["preliminary_considerations"][
                        "domain_2_variant"
                    ]
                ),
                "final_important_confounders": confounders,
                "domains": domains,
                "overall_judgement": {
                    "algorithm_suggested_overall_risk": "LOW",
                    "algorithm_verification": (
                        "ADJUDICATOR_READ_FROM_OFFICIAL_MATERIAL"
                    ),
                    "runtime_algorithm_verified": False,
                    "final_overall_risk": "LOW",
                    "algorithm_override": False,
                    "algorithm_override_rationale": None,
                    "final_predicted_direction": (
                        "TOWARDS_BENEFIT_HIGHER_EXPOSURE"
                    ),
                    "final_threatens_conclusions": "NO",
                    "supporting_domain_ids": DOMAIN_IDS,
                    "rationale": (
                        "Final synthetic overall rationale for testing."
                    ),
                    "classification_confidence": 0.8,
                },
                "limitations": [
                    "This is a synthetic engineering fixture."
                ],
                "classification_confidence": 0.8,
            }
        )
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "adjudicator_id": adjudicator_id,
        "adjudication_context_id": context_id,
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "method_context_receipts": receipts,
        "records": records,
    }


def _decision(
    prepared: dict[str, object],
    *,
    decision: str = "APPROVE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["domain_adjudication_packet"]
    assert isinstance(packet, dict)
    statements = {
        "APPROVE": (
            "I confirm all final ROBINS-E domain and overall judgements."
        ),
        "REVISE": (
            "I replace the proposal with the attached complete ROBINS-E "
            "adjudication."
        ),
        "BLOCK": (
            "I block final ROBINS-E adjudication for the reasons recorded."
        ),
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "researcher_id": "researcher-one",
        "decision": decision,
        "confirmation_statement": statements[decision],
        "reviewed_record_pmids": [
            item["pmid"] for item in packet["records"]
        ],
        "reviewed_domain_ids": DOMAIN_IDS,
        "reviewed_difference_paths": [
            {
                "pmid": record["pmid"],
                "field_path": difference["field_path"],
            }
            for record in packet["records"]
            for difference in record["source_terminal_record"][
                "comparison"
            ]["differences"]
        ],
        "reviewed_overall_judgement": True,
        "replacement_proposal": replacement,
        "rationale": "Synthetic researcher decision for testing.",
    }


class ROBINSEDomainAdjudicationWorkflowTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
        *,
        with_difference: bool = True,
    ) -> tuple[
        ROBINSEDomainAdjudicationWorkflow,
        dict[str, object],
        dict[str, object],
    ]:
        (
            root,
            source_manifest,
            target_registry,
            domain_registry,
            adjudication_registry,
        ) = _ready_domain_bundle(
            workspace,
            task_id,
            with_difference=with_difference,
        )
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
        return workflow, prepared, source_manifest

    def test_complete_chain_approves_final_domain_and_overall_judgements(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "adjudication-complete"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            proposal = _proposal(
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
                researcher_decision=_decision(prepared),
            )
            repeated = workflow.finalize_researcher_adjudication(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(prepared),
            )

            self.assertEqual(result, repeated)
            self.assertEqual(result["status"], "APPROVED")
            manifest = result["domain_adjudication_manifest"]
            self.assertTrue(
                manifest["human_domain_adjudication_completed"]
            )
            self.assertTrue(manifest["risk_of_bias_assessed"])
            self.assertTrue(manifest["overall_judgement_generated"])
            self.assertTrue(
                manifest[
                    "can_proceed_to_body_of_evidence_synthesis"
                ]
            )
            for field in (
                "runtime_algorithm_verified",
                "applicability_assessed",
                "grade_certainty_assessed",
                "body_of_evidence_synthesized",
                "can_enter_claim_ledger",
            ):
                self.assertFalse(manifest[field])
            self.assertEqual(
                len(manifest["method_context_receipts"]),
                8,
            )
            for raw in manifest["method_context_receipts"]:
                receipt = json.loads(
                    (
                        workspace / "runs" / raw["relative_path"]
                    ).read_text(encoding="utf-8")
                )
                self.assertEqual(
                    receipt["persistence"],
                    "HASH_ONLY_NO_METHOD_TEXT",
                )
                self.assertNotIn("text", receipt)
                self.assertNotIn("pages", receipt)
            events = RunEventStore(workspace / "runs").events(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.DOMAIN_DRAFTS_APPROVED,
                    RunStage.DOMAIN_ADJUDICATION_PROPOSED,
                    RunStage.DOMAIN_ADJUDICATION_CHECKED,
                    RunStage.RESEARCHER_ADJUDICATION_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = DomainAdjudicationWorkflowStore(
                workspace / "runs"
            ).load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                adjudication_id=str(manifest["adjudication_id"]),
            )
            self.assertEqual(loaded, manifest)
            proposal_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / str(prepared["workflow_id"])
                / "domain_adjudication_proposal.json"
            )
            proposal_path.write_text(
                json.dumps({"tampered": True}),
                encoding="utf-8",
            )
            with self.assertRaises(
                EvidenceArtifactIntegrityError
            ):
                DomainAdjudicationWorkflowStore(
                    workspace / "runs"
                ).load_manifest(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    adjudication_id=str(
                        manifest["adjudication_id"]
                    ),
                )

    def test_overall_method_scope_reads_pages_63_to_65(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "adjudication-overall-reader"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
                with_difference=False,
            )
            result = workflow.read_method_context(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scope_id="ROBINS_E_OVERALL",
                adjudicator_id="adjudicator-one",
                adjudication_context_id="context-one",
            )
            context = result["method_context"]
            self.assertEqual(context["page_start"], 63)
            self.assertEqual(context["page_end"], 65)
            self.assertEqual(
                [item["page_number"] for item in context["pages"]],
                [63, 64, 65],
            )

    def test_difference_receipt_evidence_and_override_fail_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "adjudication-invalid"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            proposal = _proposal(
                workflow,
                task_id=task_id,
                prepared=prepared,
            )
            missing_difference = deepcopy(proposal)
            missing_difference["records"][0][
                "difference_resolutions"
            ] = []
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "difference path",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=missing_difference,
                )
            bogus_difference = deepcopy(proposal)
            bogus_difference["records"][0][
                "difference_resolutions"
            ][0]["field_path"] = "ROBINS_E_D1.responses.1.99"
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "difference path",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=bogus_difference,
                )
            null_selected_assessor = deepcopy(proposal)
            null_selected_assessor["records"][0][
                "difference_resolutions"
            ][0]["selected_assessor"] = None
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "schema",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=null_selected_assessor,
                )
            reconciliation_with_assessor = deepcopy(proposal)
            reconciliation_with_assessor["records"][0][
                "difference_resolutions"
            ][0].update(
                {
                    "resolution_basis": (
                        "ADJUDICATOR_RECONCILIATION"
                    ),
                    "selected_assessor": "ASSESSOR_ONE",
                }
            )
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "schema",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=reconciliation_with_assessor,
                )
            missing_receipt = deepcopy(proposal)
            missing_receipt["method_context_receipts"].pop()
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "schema",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=missing_receipt,
                )
            bad_span = deepcopy(proposal)
            bad_span["records"][0]["domains"][0][
                "retained_evidence_refs"
            ][0]["span_id"] = "span_unknown"
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "unknown source evidence span",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=bad_span,
                )
            bad_question = deepcopy(proposal)
            bad_question["records"][0]["domains"][0][
                "final_signalling_responses"
            ][0]["question_id"] = "1.99"
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "Question set|question set",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=bad_question,
                )
            bad_override = deepcopy(proposal)
            bad_override["records"][0]["domains"][0][
                "final_risk"
            ] = "HIGH"
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "override flag",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=bad_override,
                )

    def test_blocked_proposal_cannot_create_final_risk_of_bias(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "adjudication-proposal-blocked"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
                with_difference=False,
            )
            proposal = _proposal(
                workflow,
                task_id=task_id,
                prepared=prepared,
            )
            proposal["records"][0].update(
                {
                    "status": "BLOCKED",
                    "blocking_reason": (
                        "The synthetic fixture cannot support a final "
                        "adjudication."
                    ),
                    "difference_resolutions": [],
                    "final_domain_1_variant": None,
                    "final_domain_2_variant": None,
                    "final_important_confounders": [],
                    "domains": [],
                    "overall_judgement": None,
                }
            )
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            result = workflow.finalize_researcher_adjudication(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(prepared),
            )
            manifest = result["domain_adjudication_manifest"]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertEqual(manifest["blocked_record_count"], 1)
            self.assertFalse(manifest["risk_of_bias_assessed"])

    def test_researcher_exact_review_revise_and_block(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "adjudication-review-set"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            proposal = _proposal(
                workflow,
                task_id=task_id,
                prepared=prepared,
            )
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            incomplete = _decision(prepared)
            incomplete["reviewed_difference_paths"] = []
            with self.assertRaisesRegex(
                DomainAdjudicationError,
                "exact records",
            ):
                workflow.finalize_researcher_adjudication(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    researcher_decision=incomplete,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "adjudication-revise"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            proposal = _proposal(
                workflow,
                task_id=task_id,
                prepared=prepared,
            )
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            replacement = deepcopy(proposal)
            replacement["records"][0]["limitations"].append(
                "Researcher-added limitation."
            )
            result = workflow.finalize_researcher_adjudication(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(
                    prepared,
                    decision="REVISE",
                    replacement=replacement,
                ),
            )
            self.assertEqual(result["status"], "APPROVED")
            self.assertEqual(
                result["domain_adjudication_manifest"][
                    "final_records"
                ],
                replacement["records"],
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "adjudication-block"
            workflow, prepared, _ = self._prepared(
                workspace,
                task_id,
            )
            proposal = _proposal(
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
                researcher_decision=_decision(
                    prepared,
                    decision="BLOCK",
                ),
            )
            manifest = result["domain_adjudication_manifest"]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertFalse(
                manifest["human_domain_adjudication_completed"]
            )
            self.assertFalse(manifest["risk_of_bias_assessed"])
            self.assertFalse(
                manifest[
                    "can_proceed_to_body_of_evidence_synthesis"
                ]
            )


if __name__ == "__main__":
    unittest.main()
