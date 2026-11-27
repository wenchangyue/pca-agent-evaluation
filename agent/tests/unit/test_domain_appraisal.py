from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pca_research_agent.evidence.appraisal_dossier import (
    AppraisalTargetDossierWorkflow,
)
from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.domain_appraisal import (
    DomainAppraisalError,
    DomainAppraisalWorkflowStore,
    ROBINSEDomainAppraisalWorkflow,
)
from pca_research_agent.evidence.domain_appraisal_contracts import (
    DomainAppraisalContractRegistry,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_appraisal_dossier import (
    _decision,
    _proposal,
    _review,
    _selection,
    _source,
)
from tests.unit.test_method_materials import FAKE_PDF

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _domain_registry(directory: Path) -> DomainAppraisalContractRegistry:
    payload = json.loads(
        (PROJECT_ROOT / "registry" / "domain_appraisal" / "robins_e_2024.json").read_text(
            encoding="utf-8"
        )
    )
    payload["supported_material_sha256"] = hashlib.sha256(FAKE_PDF).hexdigest()
    directory.mkdir()
    (directory / "robins_e_2024.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return DomainAppraisalContractRegistry(directory)


def _approved_dossier(
    workspace: Path,
    task_id: str,
) -> tuple[
    Path,
    dict[str, object],
    object,
    DomainAppraisalContractRegistry,
]:
    root, material, target_registry = _source(workspace, task_id=task_id)
    dossier = AppraisalTargetDossierWorkflow(
        root,
        target_registry=target_registry,
    )
    prepared = dossier.prepare(
        task_id=task_id,
        method_material_workflow_id=str(material["workflow_id"]),
        method_material_resolution_id=str(material["resolution_id"]),
    )
    context = dossier.materialize_context(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        section_selection=_selection(prepared),
    )
    proposal = _proposal(context)
    dossier.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        appraisal_dossier_proposal=proposal,
    )
    dossier.finalize_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_review(proposal),
    )
    result = dossier.confirm_target(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_decision(proposal),
    )
    return (
        root,
        result["appraisal_dossier_manifest"],
        target_registry,
        _domain_registry(workspace / "domain-contracts"),
    )


def _domain_selection(prepared: dict[str, object]) -> dict[str, object]:
    index = prepared["domain_appraisal_index"]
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
                "domains": [
                    {
                        "domain_id": f"ROBINS_E_D{number}",
                        "selected_section_ids": [
                            section["section_id"] for section in record["sections"]
                        ],
                        "selection_rationale": ("Fixture selects the available method section."),
                    }
                    for number in range(1, 8)
                ],
            }
            for record in index["records"]
        ],
    }


def _assessor_draft(
    workflow: ROBINSEDomainAppraisalWorkflow,
    task_id: str,
    context_result: dict[str, object],
    contract: dict[str, object],
    *,
    role: str,
    assessor_id: str,
    context_id: str,
) -> dict[str, object]:
    context = context_result["domain_appraisal_context"]
    assert isinstance(context, dict)
    method_context_receipts = []
    for domain_id in [f"ROBINS_E_D{number}" for number in range(1, 8)]:
        method_result = workflow.read_method_context(
            task_id=task_id,
            workflow_id=str(context["workflow_id"]),
            domain_id=domain_id,
            assessor_role=role,
            assessment_context_id=context_id,
        )
        method_context_receipts.append(method_result["method_context_receipt"])
    domains_by_id = {item["domain_id"]: item for item in contract["domains"]}
    records = []
    for record in context["records"]:
        section = record["selected_sections"][0]
        quote = section["text"][:100]
        span_id = f"span_domain_{record['pmid']}"
        domains = []
        for domain_id in [f"ROBINS_E_D{number}" for number in range(1, 8)]:
            contract_domain = domains_by_id[domain_id]
            variant_id = "A" if domain_id in {"ROBINS_E_D1", "ROBINS_E_D2"} else "DEFAULT"
            question_ids = next(
                item["signalling_question_ids"]
                for item in contract_domain["variants"]
                if item["variant_id"] == variant_id
            )
            domains.append(
                {
                    "domain_id": domain_id,
                    "variant_id": variant_id,
                    "signalling_responses": [
                        {
                            "question_id": question_id,
                            "response_code": "Y",
                            "evidence_span_ids": [span_id],
                            "rationale": ("The synthetic section supports this fixture response."),
                            "official_option_compatibility_asserted": True,
                        }
                        for question_id in question_ids
                    ],
                    "algorithm_suggested_risk": "LOW",
                    "algorithm_verification": ("ASSESSOR_READ_FROM_OFFICIAL_MATERIAL"),
                    "runtime_algorithm_verified": False,
                    "proposed_risk": "LOW",
                    "algorithm_override": False,
                    "algorithm_override_rationale": None,
                    "judgement_evidence_span_ids": [span_id],
                    "predicted_direction": ("TOWARDS_BENEFIT_HIGHER_EXPOSURE"),
                    "threatens_conclusions": "NO",
                    "domain_rationale": ("Synthetic fixture rationale for the domain draft."),
                    "missing_information": [],
                    "classification_confidence": 0.8,
                }
            )
        records.append(
            {
                "pmid": record["pmid"],
                "pmcid": record["pmcid"],
                "method_id": record["method_id"],
                "method_version": record["method_version"],
                "domain_contract_id": record["domain_contract_id"],
                "domain_contract_version": (record["domain_contract_version"]),
                "status": "COMPLETE",
                "blocking_reason": None,
                "evidence_spans": [
                    {
                        "span_id": span_id,
                        "source_type": "FULL_TEXT_SECTION",
                        "source_id": section["section_id"],
                        "start_char": 0,
                        "end_char": len(quote),
                        "quote": quote,
                        "quote_sha256": _sha256(quote),
                    }
                ],
                "preliminary_considerations": {
                    "domain_1_variant": "A",
                    "domain_2_variant": "A",
                    "variant_evidence_span_ids": [span_id],
                    "important_confounders": [
                        {
                            "name": "Synthetic confounder",
                            "evidence_span_ids": [span_id],
                            "rationale": ("Included only to test the workflow contract."),
                        }
                    ],
                    "rationale": ("Synthetic preliminary considerations for testing."),
                },
                "domains": domains,
                "limitations": ["This is a synthetic engineering fixture."],
                "classification_confidence": 0.8,
            }
        )
    return {
        "schema_version": "1.0.0",
        "workflow_id": context["workflow_id"],
        "claim_id": context["claim_id"],
        "assessor_role": role,
        "assessor_id": assessor_id,
        "assessment_context_id": context_id,
        "independent_assessment": True,
        "assessor_one_draft_seen": False,
        "model_provenance": {
            "provider": "openai" if role == "ASSESSOR_ONE" else "anthropic",
            "model": "gpt-5.6" if role == "ASSESSOR_ONE" else "claude-verifier",
            "mode": "CODEX_HOST" if role == "ASSESSOR_ONE" else "PROVIDER_API",
            "reasoning_effort": "high",
        },
        "method_context_receipts": method_context_receipts,
        "records": records,
    }


class ROBINSEDomainAppraisalWorkflowTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        ROBINSEDomainAppraisalWorkflow,
        dict[str, object],
        dict[str, object],
        dict[str, object],
    ]:
        root, dossier_manifest, target_registry, domain_registry = _approved_dossier(
            workspace, task_id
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
            (workspace / "domain-contracts" / "robins_e_2024.json").read_text(encoding="utf-8")
        )
        return workflow, prepared, context, contract

    def test_complete_two_assessor_chain_is_ready_for_adjudication(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-complete"
            workflow, prepared, context, contract = self._prepared(
                workspace,
                task_id,
            )
            first = _assessor_draft(
                workflow,
                task_id,
                context,
                contract,
                role="ASSESSOR_ONE",
                assessor_id="assessor-one",
                context_id="context-one",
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
                context_id="context-two",
            )
            result = workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                draft=second,
            )
            repeated = workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                draft=second,
            )

            self.assertEqual(result, repeated)
            self.assertEqual(result["status"], "READY_FOR_ADJUDICATION")
            manifest = result["domain_appraisal_manifest"]
            self.assertTrue(manifest["domain_drafts_completed"])
            self.assertTrue(manifest["two_independent_assessors_completed"])
            self.assertTrue(manifest["can_proceed_to_domain_adjudication"])
            self.assertEqual(manifest["difference_count"], 0)
            self.assertEqual(len(manifest["method_context_receipts"]), 14)
            for reference in manifest["method_context_receipts"]:
                receipt = json.loads(
                    (workspace / "runs" / reference["relative_path"]).read_text(encoding="utf-8")
                )
                self.assertEqual(
                    receipt["persistence"],
                    "HASH_ONLY_NO_METHOD_TEXT",
                )
                self.assertNotIn("text", receipt)
                self.assertNotIn("pages", receipt)
            for field in (
                "runtime_algorithm_verified",
                "human_domain_adjudication_completed",
                "risk_of_bias_assessed",
                "overall_judgement_generated",
                "applicability_assessed",
                "grade_certainty_assessed",
                "body_of_evidence_synthesized",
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
                    RunStage.APPRAISAL_TARGET_APPROVED,
                    RunStage.DOMAIN_SECTIONS_SELECTED,
                    RunStage.DOMAIN_ASSESSOR_ONE_SUBMITTED,
                    RunStage.DOMAIN_ASSESSOR_ONE_CHECKED,
                    RunStage.DOMAIN_ASSESSOR_TWO_SUBMITTED,
                    RunStage.DOMAIN_COMPARISON_COMPLETED,
                    RunStage.APPROVED,
                ],
            )
            loaded = DomainAppraisalWorkflowStore(workspace / "runs").load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                draft_bundle_id=str(manifest["draft_bundle_id"]),
            )
            self.assertEqual(loaded, manifest)

    def test_question_response_difference_is_preserved_for_e2c3(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-difference"
            workflow, prepared, context, contract = self._prepared(
                workspace,
                task_id,
            )
            first = _assessor_draft(
                workflow,
                task_id,
                context,
                contract,
                role="ASSESSOR_ONE",
                assessor_id="assessor-one",
                context_id="context-one",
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
                context_id="context-two",
            )
            second["records"][0]["domains"][0]["signalling_responses"][0]["response_code"] = "PY"
            result = workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                draft=second,
            )

            self.assertEqual(result["status"], "READY_FOR_ADJUDICATION")
            differences = result["domain_appraisal_comparison"]["records"][0]["differences"]
            self.assertEqual(len(differences), 1)
            self.assertEqual(
                differences[0]["field_path"],
                "ROBINS_E_D1.responses.1.1",
            )

    def test_confounder_evidence_difference_is_preserved_for_e2c3(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-confounder-difference"
            workflow, prepared, context, contract = self._prepared(
                workspace,
                task_id,
            )
            first = _assessor_draft(
                workflow,
                task_id,
                context,
                contract,
                role="ASSESSOR_ONE",
                assessor_id="assessor-one",
                context_id="context-one",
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
                context_id="context-two",
            )
            second["records"][0]["preliminary_considerations"]["important_confounders"][0][
                "rationale"
            ] = "A distinct synthetic confounder rationale."
            result = workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                draft=second,
            )

            differences = result["domain_appraisal_comparison"]["records"][0]["differences"]
            self.assertEqual(len(differences), 1)
            self.assertEqual(
                differences[0]["field_path"],
                "preliminary.important_confounders",
            )

    def test_wrong_span_offset_and_incomplete_question_set_fail(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-invalid"
            workflow, prepared, context, contract = self._prepared(
                workspace,
                task_id,
            )
            draft = _assessor_draft(
                workflow,
                task_id,
                context,
                contract,
                role="ASSESSOR_ONE",
                assessor_id="assessor-one",
                context_id="context-one",
            )
            missing_receipt = deepcopy(draft)
            missing_receipt["method_context_receipts"].pop()
            with self.assertRaisesRegex(
                DomainAppraisalError,
                "D1-D7 method-context receipts",
            ):
                workflow.submit_assessor_one(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    draft=missing_receipt,
                )
            wrong_offset = deepcopy(draft)
            wrong_offset["records"][0]["evidence_spans"][0]["start_char"] = 1
            with self.assertRaisesRegex(DomainAppraisalError, "offset"):
                workflow.submit_assessor_one(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    draft=wrong_offset,
                )
            incomplete = deepcopy(draft)
            incomplete["records"][0]["domains"][0]["signalling_responses"].pop()
            with self.assertRaisesRegex(
                DomainAppraisalError,
                "Question set",
            ):
                workflow.submit_assessor_one(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    draft=incomplete,
                )

    def test_second_assessor_requires_distinct_identity_and_context(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-independence"
            workflow, prepared, context, contract = self._prepared(
                workspace,
                task_id,
            )
            first = _assessor_draft(
                workflow,
                task_id,
                context,
                contract,
                role="ASSESSOR_ONE",
                assessor_id="same-assessor",
                context_id="same-context",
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
                assessor_id="same-assessor",
                context_id="same-context",
            )
            with self.assertRaisesRegex(
                DomainAppraisalError,
                "distinct assessor",
            ):
                workflow.submit_assessor_two(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    draft=second,
                )

    def test_blocked_assessor_record_blocks_batch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-blocked"
            workflow, prepared, context, contract = self._prepared(
                workspace,
                task_id,
            )
            first = _assessor_draft(
                workflow,
                task_id,
                context,
                contract,
                role="ASSESSOR_ONE",
                assessor_id="assessor-one",
                context_id="context-one",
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
                context_id="context-two",
            )
            second["records"][0].update(
                {
                    "status": "BLOCKED",
                    "blocking_reason": ("The official algorithm could not be read reliably."),
                    "evidence_spans": [],
                    "preliminary_considerations": None,
                    "domains": [],
                }
            )
            result = workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                draft=second,
            )
            manifest = result["domain_appraisal_manifest"]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertFalse(manifest["domain_drafts_completed"])
            self.assertFalse(manifest["can_proceed_to_domain_adjudication"])

    def test_cached_pdf_path_and_bytes_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            cache = workspace / "cache"
            workflow = ROBINSEDomainAppraisalWorkflow(
                workspace / "runs",
                method_cache_root=cache,
            )
            material_sha256 = hashlib.sha256(FAKE_PDF).hexdigest()
            method_id = "pca.method.robins_e_2024"
            method_version = "0.1.0"
            cache_key = (Path(method_id) / method_version / f"{material_sha256}.pdf").as_posix()
            arguments = {
                "method_id": method_id,
                "method_version": method_version,
                "expected_sha256": material_sha256,
            }

            for invalid_key in (
                "/tmp/robins-e.pdf",
                f"{method_id}/{method_version}/../robins-e.pdf",
            ):
                with (
                    self.subTest(cache_key=invalid_key),
                    self.assertRaisesRegex(
                        DomainAppraisalError,
                        "cache key",
                    ),
                ):
                    workflow._resolve_cached_pdf(
                        invalid_key,
                        **arguments,
                    )

            with self.assertRaisesRegex(
                DomainAppraisalError,
                "missing or unsafe",
            ):
                workflow._resolve_cached_pdf(cache_key, **arguments)

            cached_pdf = cache / cache_key
            cached_pdf.parent.mkdir(parents=True)
            real_pdf = cache / "real.pdf"
            real_pdf.write_bytes(FAKE_PDF)
            cached_pdf.symlink_to(real_pdf)
            with self.assertRaisesRegex(
                DomainAppraisalError,
                "symbolic link",
            ):
                workflow._resolve_cached_pdf(cache_key, **arguments)

            cached_pdf.unlink()
            cached_pdf.write_bytes(b"%PDF-corrupted")
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "bytes differ",
            ):
                workflow._resolve_cached_pdf(cache_key, **arguments)

    def test_method_reader_rejects_encryption_and_page_count_mismatch(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-method-reader"
            workflow, prepared, _, _ = self._prepared(
                workspace,
                task_id,
            )
            read_arguments = {
                "task_id": task_id,
                "workflow_id": str(prepared["workflow_id"]),
                "domain_id": "ROBINS_E_D1",
                "assessor_role": "ASSESSOR_ONE",
                "assessment_context_id": "context-one",
            }

            encrypted = SimpleNamespace(is_encrypted=True, pages=[])
            with (
                patch(
                    "pca_research_agent.evidence.domain_appraisal.PdfReader",
                    return_value=encrypted,
                ),
                self.assertRaisesRegex(
                    DomainAppraisalError,
                    "encrypted",
                ),
            ):
                workflow.read_method_context(**read_arguments)

            wrong_page_count = SimpleNamespace(
                is_encrypted=False,
                pages=[None] * 69,
            )
            with (
                patch(
                    "pca_research_agent.evidence.domain_appraisal.PdfReader",
                    return_value=wrong_page_count,
                ),
                self.assertRaisesRegex(
                    DomainAppraisalError,
                    "page count",
                ),
            ):
                workflow.read_method_context(**read_arguments)

    def test_contract_page_range_cannot_exceed_verified_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "domain-page-range"
            root, dossier_manifest, target_registry, _ = _approved_dossier(
                workspace,
                task_id,
            )
            payload = json.loads(
                (PROJECT_ROOT / "registry" / "domain_appraisal" / "robins_e_2024.json").read_text(
                    encoding="utf-8"
                )
            )
            payload["supported_material_sha256"] = hashlib.sha256(FAKE_PDF).hexdigest()
            payload["domains"][-1]["page_end"] = 71
            registry_directory = workspace / "page-range-contract"
            registry_directory.mkdir()
            (registry_directory / "robins_e_2024.json").write_text(
                json.dumps(payload),
                encoding="utf-8",
            )
            workflow = ROBINSEDomainAppraisalWorkflow(
                root,
                method_cache_root=workspace / "cache",
                domain_registry=DomainAppraisalContractRegistry(registry_directory),
                dossier_target_registry=target_registry,
            )
            prepared = workflow.prepare(
                task_id=task_id,
                dossier_workflow_id=str(dossier_manifest["workflow_id"]),
                dossier_id=str(dossier_manifest["dossier_id"]),
            )
            workflow.materialize_context(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                section_selection=_domain_selection(prepared),
            )
            with self.assertRaisesRegex(
                DomainAppraisalError,
                "page count",
            ):
                workflow.read_method_context(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    domain_id="ROBINS_E_D7",
                    assessor_role="ASSESSOR_ONE",
                    assessment_context_id="context-one",
                )
