from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.body_evidence import (
    BodyEvidenceAssemblyError,
    _require_body_evidence_source_methods,
)
from pca_research_agent.evidence.external_appraisal_import import (
    INTENDED_USE,
    METHOD_ID,
    ExternalAppraisalImportError,
    ExternalPrognosticAppraisalImportWorkflow,
    require_method_aware_downstream,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage, RunStatus
from tests.unit.test_full_text import (
    PMID,
    FakePMCAdapter,
    _approved_appraisal,
    _local_input_manifest,
    _synthetic_article_pdf,
    _workflow,
)


def _source(
    workspace: Path,
    *,
    task_id: str,
    text: str = "AR signaling in prostate cancer. Cohort Methods and Results.",
) -> tuple[Path, dict[str, object], dict[str, object]]:
    root = workspace / "runs"
    input_root = workspace / "local-full-text"
    input_root.mkdir()
    appraisal_workflow_id, appraisal_id = _approved_appraisal(
        root,
        task_id=task_id,
        claim_type="PROGNOSTIC_FACTOR",
    )
    pdf = _synthetic_article_pdf(text)
    (input_root / "article.pdf").write_bytes(pdf)
    manifest = _workflow(
        root,
        FakePMCAdapter(id_record={"requested-id": PMID, "pmid": PMID}),
        local_full_text_root=input_root,
    ).materialize(
        task_id=task_id,
        appraisal_workflow_id=appraisal_workflow_id,
        appraisal_id=appraisal_id,
        user_provided_full_text_inputs=_local_input_manifest(pdf),
    )["full_text_method_manifest"]
    snapshot_reference = manifest["records"][0]["section_snapshot_artifact"]
    snapshot = json.loads((root / snapshot_reference["relative_path"]).read_text(encoding="utf-8"))
    return root, manifest, snapshot


def _prepare(
    workspace: Path,
    *,
    task_id: str,
    text: str = "AR signaling in prostate cancer. Cohort Methods and Results.",
) -> tuple[
    ExternalPrognosticAppraisalImportWorkflow,
    dict[str, object],
    dict[str, object],
]:
    root, manifest, snapshot = _source(workspace, task_id=task_id, text=text)
    workflow = ExternalPrognosticAppraisalImportWorkflow(root)
    prepared = workflow.prepare(
        task_id=task_id,
        full_text_workflow_id=str(manifest["workflow_id"]),
        full_text_materialization_id=str(manifest["materialization_id"]),
        intended_use=INTENDED_USE,
        local_file_sha256=str(snapshot["source_file_sha256"]),
    )
    return workflow, prepared, snapshot


def _span(
    prepared: dict[str, object],
    snapshot: dict[str, object],
    *,
    span_id: str,
    start: int = 0,
    end: int = 20,
) -> dict[str, object]:
    context = prepared["external_appraisal_context"]
    assert isinstance(context, dict)
    sections = snapshot["sections"]
    assert isinstance(sections, list)
    section = sections[0]
    assert isinstance(section, dict)
    text = str(section["text"])
    quote = text[start:end]
    return {
        "span_id": _opaque_id("span", span_id, size=12),
        "source_artifact_sha256": context["source_section_snapshot"]["sha256"],
        "section_id": section["section_id"],
        "section_text_sha256": section["text_sha256"],
        "start_char": start,
        "end_char": end,
        "quote": quote,
        "quote_sha256": hashlib.sha256(quote.encode()).hexdigest(),
    }


def _submission(
    prepared: dict[str, object],
    snapshot: dict[str, object],
    *,
    assessor_id: str,
    changed_slot: int | None = None,
) -> dict[str, object]:
    return {
        "assessor_id": _opaque_id("actor", assessor_id),
        "assessment_date": "2026-08-12",
        "attestations": {
            "lawful_method_access_attested": True,
            "completed_outside_agent_attested": True,
            "qualified_assessor_attested": True,
            "independent_completion_attested": True,
        },
        "slots": [
            {
                "slot_index": index,
                "judgement": "HIGH" if index == changed_slot else "LOW",
                "information_status": "ADEQUATE_INFORMATION",
                "evidence_spans": [
                    _span(
                        prepared,
                        snapshot,
                        span_id=f"span-{assessor_id}-{index}",
                    )
                ],
            }
            for index in range(1, 7)
        ],
    }


def _opaque_id(prefix: str, label: str, *, size: int = 16) -> str:
    if label.startswith(f"{prefix}_"):
        return label
    return f"{prefix}_{hashlib.sha256(label.encode()).hexdigest()[:size]}"


def _review(*, reviewer_id: str = "scientific-reviewer") -> dict[str, object]:
    return {
        "reviewer_id": _opaque_id("actor", reviewer_id),
        "action": "APPROVE_IMPORT",
        "checklist": {
            "scope_matches": True,
            "source_lineage_complete": True,
            "evidence_spans_resolve": True,
            "method_boundary_honest": True,
            "no_downstream_authority": True,
        },
        "accepted_limitations": [
            "ACTOR_IDENTITY_UNVERIFIED",
            "ASSESSOR_QUALIFICATION_UNVERIFIED",
            "ASSESSOR_INDEPENDENCE_UNVERIFIED",
        ],
    }


def _decision(*, researcher_id: str = "researcher") -> dict[str, object]:
    return {
        "researcher_id": _opaque_id("actor", researcher_id),
        "action": "APPROVE_IMPORT",
        "confirmations": {
            "exact_claim_and_source": True,
            "two_external_assessments": True,
            "adjudication_if_required": True,
            "external_method_boundary": True,
            "identity_limitations": True,
            "no_automated_quips_claim": True,
            "no_downstream_authority": True,
        },
    }


class ExternalPrognosticAppraisalImportTests(unittest.TestCase):
    def test_agreement_path_is_write_once_recoverable_and_downstream_denied(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-agreement"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            first = _submission(prepared, snapshot, assessor_id="assessor-one")
            second = _submission(prepared, snapshot, assessor_id="assessor-two")

            workflow.submit_assessor_one(task_id=task_id, workflow_id=workflow_id, submission=first)
            recovered = ExternalPrognosticAppraisalImportWorkflow(workspace / "runs")
            self.assertEqual(
                recovered.current_state(task_id=task_id, workflow_id=workflow_id)["next_action"],
                "submit_external_appraisal_assessor_two",
            )
            compared = recovered.submit_assessor_two(
                task_id=task_id, workflow_id=workflow_id, submission=second
            )
            self.assertEqual(compared["comparison"]["status"], "AGREEMENT")
            rechecked = recovered.deterministic_recheck(task_id=task_id, workflow_id=workflow_id)
            self.assertEqual(
                rechecked["external_appraisal_recheck"]["project_summary_judgement"],
                "LOW",
            )
            self.assertEqual(
                rechecked["external_appraisal_recheck"]["checks"],
                [
                    "PRIOR_STAGE_ARTIFACTS_MATCH_RUN_EVENTS",
                    "CURRENT_FULL_TEXT_TERMINAL_AND_HASHES_REVERIFIED",
                    "PMID_METADATA_MATCHES_BOUND_ARTIFACT",
                    "FIXED_EXTERNAL_METHOD_IDENTITY_BOUND",
                    "TWO_SEPARATE_COMPLETE_SUBMISSIONS_PRESENT",
                    "SIX_ORDERED_OPAQUE_SLOTS_PRESENT",
                    "NO_CALLER_SUPPLIED_OVERALL_OR_APPROVAL_FIELD",
                    "ALL_DISAGREEMENTS_RESOLVED_ONCE_IF_REQUIRED",
                    "EVIDENCE_SPANS_MATCH_EXACT_SOURCE_OFFSETS_AND_HASHES",
                    "DECLARED_ACTOR_ROLES_PAIRWISE_DISTINCT_SO_FAR",
                    "PROJECT_SUMMARY_DERIVED_BY_VERSIONED_POLICY",
                    "ALL_DOWNSTREAM_PERMISSION_FLAGS_FALSE",
                ],
            )
            self.assertEqual(
                len(rechecked["external_appraisal_recheck"]["final_slots"][0]["evidence_spans"]),
                1,
            )
            recovered.submit_scientific_review(
                task_id=task_id, workflow_id=workflow_id, review=_review()
            )
            terminal = recovered.confirm_researcher_decision(
                task_id=task_id, workflow_id=workflow_id, decision=_decision()
            )
            replayed = recovered.confirm_researcher_decision(
                task_id=task_id, workflow_id=workflow_id, decision=_decision()
            )

            self.assertEqual(terminal, replayed)
            manifest = terminal["external_appraisal_import_manifest"]
            self.assertEqual(manifest["method_id"], METHOD_ID)
            self.assertFalse(manifest["automated_appraisal"])
            self.assertTrue(manifest["external_appraisal_import_complete"])
            self.assertTrue(all(value is False for value in manifest["permissions"].values()))
            self.assertEqual(
                terminal["run_state"]["status"],
                RunStatus.EXTERNAL_APPRAISAL_IMPORTED.value,
            )
            self.assertEqual(
                recovered.current_state(task_id=task_id, workflow_id=workflow_id)["next_action"],
                None,
            )
            self.assertEqual(
                [
                    event.stage
                    for event in RunEventStore(workspace / "runs").events(
                        task_id=task_id, workflow_id=workflow_id
                    )
                ],
                [
                    RunStage.EXTERNAL_APPRAISAL_CONTEXT_PREPARED,
                    RunStage.EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED,
                    RunStage.EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED,
                    RunStage.EXTERNAL_APPRAISAL_COMPARED,
                    RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED,
                    RunStage.EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED,
                    RunStage.EXTERNAL_APPRAISAL_RESEARCHER_DECIDED,
                    RunStage.EXTERNAL_APPRAISAL_IMPORTED,
                ],
            )

    def test_disagreement_requires_complete_adjudication_and_distinct_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-adjudication"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_assessor_one(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(prepared, snapshot, assessor_id="assessor-one"),
            )
            compared = workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(
                    prepared,
                    snapshot,
                    assessor_id="assessor-two",
                    changed_slot=2,
                ),
            )
            self.assertEqual(compared["status"], "ADJUDICATION_REQUIRED")
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "Cannot read external appraisal JSON",
            ):
                workflow.deterministic_recheck(
                    task_id=task_id,
                    workflow_id=workflow_id,
                )
            resolution = {
                "slot_index": 2,
                "judgement": "HIGH",
                "information_status": "ADEQUATE_INFORMATION",
                "evidence_spans": [
                    _span(
                        prepared,
                        snapshot,
                        span_id="span-adjudicator-2",
                    )
                ],
            }
            with self.assertRaisesRegex(ExternalAppraisalImportError, "adjudicator ID must differ"):
                workflow.submit_adjudication(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    adjudication={
                        "adjudicator_id": _opaque_id("actor", "assessor-one"),
                        "attestations": _submission(prepared, snapshot, assessor_id="x")[
                            "attestations"
                        ],
                        "resolutions": [resolution],
                    },
                )
            with self.assertRaisesRegex(ExternalAppraisalImportError, "exactly once"):
                workflow.submit_adjudication(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    adjudication={
                        "adjudicator_id": _opaque_id("actor", "adjudicator"),
                        "attestations": _submission(prepared, snapshot, assessor_id="x")[
                            "attestations"
                        ],
                        "resolutions": [resolution, deepcopy(resolution)],
                    },
                )
            extra_resolution = deepcopy(resolution)
            extra_resolution["slot_index"] = 3
            with self.assertRaisesRegex(ExternalAppraisalImportError, "exactly once"):
                workflow.submit_adjudication(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    adjudication={
                        "adjudicator_id": _opaque_id("actor", "adjudicator"),
                        "attestations": _submission(prepared, snapshot, assessor_id="x")[
                            "attestations"
                        ],
                        "resolutions": [resolution, extra_resolution],
                    },
                )
            workflow.submit_adjudication(
                task_id=task_id,
                workflow_id=workflow_id,
                adjudication={
                    "adjudicator_id": _opaque_id("actor", "adjudicator"),
                    "attestations": _submission(prepared, snapshot, assessor_id="x")[
                        "attestations"
                    ],
                    "resolutions": [resolution],
                },
            )
            rechecked = workflow.deterministic_recheck(task_id=task_id, workflow_id=workflow_id)
            self.assertEqual(
                rechecked["external_appraisal_recheck"]["project_summary_judgement"],
                "HIGH",
            )
            with self.assertRaisesRegex(ExternalAppraisalImportError, "reviewer ID must differ"):
                workflow.submit_scientific_review(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    review=_review(reviewer_id="adjudicator"),
                )

    def test_closed_contract_wrong_offsets_conflicts_and_method_content_fail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-negative"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            invalid = _submission(prepared, snapshot, assessor_id="assessor-one")
            invalid["overall_judgement"] = "LOW"
            with self.assertRaisesRegex(ExternalAppraisalImportError, "extra"):
                workflow.submit_assessor_one(
                    task_id=task_id, workflow_id=workflow_id, submission=invalid
                )

            invalid = _submission(prepared, snapshot, assessor_id="assessor-one")
            invalid["slots"][0]["evidence_spans"][0]["start_char"] = 1
            with self.assertRaisesRegex(ExternalAppraisalImportError, "exact source offsets"):
                workflow.submit_assessor_one(
                    task_id=task_id, workflow_id=workflow_id, submission=invalid
                )

            first = _submission(prepared, snapshot, assessor_id="assessor-one")
            workflow.submit_assessor_one(task_id=task_id, workflow_id=workflow_id, submission=first)
            conflict = deepcopy(first)
            conflict["assessment_date"] = "2026-08-11"
            with self.assertRaisesRegex(Exception, "immutable external appraisal Artifact differs"):
                workflow.submit_assessor_one(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    submission=conflict,
                )

            with self.assertRaisesRegex(ExternalAppraisalImportError, "incompatible"):
                require_method_aware_downstream(
                    artifact_method_id=METHOD_ID,
                    expected_method_id="pca.method.robins_e_2024@0.1.0",
                )

            with self.assertRaisesRegex(BodyEvidenceAssemblyError, "incompatible"):
                _require_body_evidence_source_methods(
                    {
                        "final_records": [
                            {
                                "method_id": "pca.method.quips_2013",
                                "method_version": "0.1.0",
                            }
                        ]
                    }
                )

    def test_opaque_ids_preapproved_package_and_block_review_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-opaque-contract"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])

            smuggled = _submission(prepared, snapshot, assessor_id="assessor-one")
            smuggled["assessor_id"] = "actor_Was.the.study.sample.adequately.described.and.reviewed"
            with self.assertRaisesRegex(ExternalAppraisalImportError, "schema validation"):
                workflow.submit_assessor_one(
                    task_id=task_id, workflow_id=workflow_id, submission=smuggled
                )

            smuggled = _submission(prepared, snapshot, assessor_id="assessor-one")
            smuggled["slots"][0]["evidence_spans"][0]["span_id"] = (
                "span_Was.the.study.sample.adequately.described.and.reviewed"
            )
            with self.assertRaisesRegex(ExternalAppraisalImportError, "schema validation"):
                workflow.submit_assessor_one(
                    task_id=task_id, workflow_id=workflow_id, submission=smuggled
                )

            preapproved = _submission(prepared, snapshot, assessor_id="assessor-one")
            preapproved["preapproved_package"] = {"overall_judgement": "LOW"}
            with self.assertRaisesRegex(ExternalAppraisalImportError, "extra"):
                workflow.submit_assessor_one(
                    task_id=task_id, workflow_id=workflow_id, submission=preapproved
                )

            workflow.submit_assessor_one(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(prepared, snapshot, assessor_id="assessor-one"),
            )
            workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(prepared, snapshot, assessor_id="assessor-two"),
            )
            workflow.deterministic_recheck(task_id=task_id, workflow_id=workflow_id)
            blocked_review = _review()
            blocked_review["action"] = "BLOCK"
            blocked_review["checklist"]["source_lineage_complete"] = False
            result = workflow.submit_scientific_review(
                task_id=task_id,
                workflow_id=workflow_id,
                review=blocked_review,
            )
            self.assertEqual(result["status"], "BLOCKED")
            with self.assertRaisesRegex(
                ExternalAppraisalImportError,
                "blocked scientific review",
            ):
                workflow.confirm_researcher_decision(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    decision=_decision(),
                )

    def test_prepare_rejects_wrong_local_hash_and_stage_load_rescans_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-source-and-credential"
            root, manifest, snapshot = _source(workspace, task_id=task_id)
            workflow = ExternalPrognosticAppraisalImportWorkflow(root)
            with self.assertRaisesRegex(ExternalAppraisalImportError, "local file hash differs"):
                workflow.prepare(
                    task_id=task_id,
                    full_text_workflow_id=str(manifest["workflow_id"]),
                    full_text_materialization_id=str(manifest["materialization_id"]),
                    intended_use=INTENDED_USE,
                    local_file_sha256="0" * 64,
                )

            prepared = workflow.prepare(
                task_id=task_id,
                full_text_workflow_id=str(manifest["workflow_id"]),
                full_text_materialization_id=str(manifest["materialization_id"]),
                intended_use=INTENDED_USE,
                local_file_sha256=str(snapshot["source_file_sha256"]),
            )
            workflow_id = str(prepared["workflow_id"])
            context_path = (
                root / task_id / "workflows" / workflow_id / "external_appraisal_context.json"
            )
            context = json.loads(context_path.read_text(encoding="utf-8"))
            context["api_key"] = "not-a-real-secret"
            context_path.write_text(json.dumps(context), encoding="utf-8")
            with (
                patch(
                    "pca_research_agent.evidence.external_appraisal_import._validate_artifact",
                    return_value=None,
                ),
                self.assertRaisesRegex(ExternalAppraisalImportError, "sensitive field"),
            ):
                workflow._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="external_appraisal_context",
                )

    def test_merge_overflow_is_rejected_before_write_and_new_attempt_is_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-overflow"
            workflow, prepared, snapshot = _prepare(
                workspace,
                task_id=task_id,
                text="AR signaling in prostate cancer. " + "0123456789" * 40,
            )
            workflow_id = str(prepared["workflow_id"])
            first = _submission(prepared, snapshot, assessor_id="assessor-one")
            second = _submission(prepared, snapshot, assessor_id="assessor-two")
            first["slots"][0]["evidence_spans"] = [
                _span(prepared, snapshot, span_id=f"first-{index}", start=index, end=index + 1)
                for index in range(5)
            ]
            second["slots"][0]["evidence_spans"] = [
                _span(
                    prepared,
                    snapshot,
                    span_id=f"second-{index}",
                    start=10 + index,
                    end=11 + index,
                )
                for index in range(5)
            ]
            workflow.submit_assessor_one(task_id=task_id, workflow_id=workflow_id, submission=first)
            with self.assertRaisesRegex(ExternalAppraisalImportError, "final slot budget"):
                workflow.submit_assessor_two(
                    task_id=task_id, workflow_id=workflow_id, submission=second
                )
            second_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / workflow_id
                / "external_assessor_two_submission.json"
            )
            self.assertFalse(second_path.exists())

            context = prepared["external_appraisal_context"]
            retry = workflow.prepare(
                task_id=task_id,
                full_text_workflow_id=str(context["source_full_text_workflow_id"]),
                full_text_materialization_id=str(context["source_full_text_materialization_id"]),
                intended_use=INTENDED_USE,
                local_file_sha256=str(context["source_file_sha256"]),
                attempt_number=2,
            )
            self.assertNotEqual(retry["workflow_id"], workflow_id)
            self.assertEqual(retry["external_appraisal_context"]["attempt_number"], 2)

    def test_lost_response_recovery_after_comparison_recheck_and_manifest_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-recovery-boundaries"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            first = _submission(prepared, snapshot, assessor_id="assessor-one")
            second = _submission(prepared, snapshot, assessor_id="assessor-two")
            workflow.submit_assessor_one(task_id=task_id, workflow_id=workflow_id, submission=first)

            original_append = workflow._events.append

            def fail_comparison_once(**kwargs: object) -> object:
                if kwargs["stage"] is RunStage.EXTERNAL_APPRAISAL_COMPARED:
                    raise RuntimeError("simulated response loss after comparison write")
                return original_append(**kwargs)

            with (
                patch.object(workflow._events, "append", side_effect=fail_comparison_once),
                self.assertRaisesRegex(RuntimeError, "comparison write"),
            ):
                workflow.submit_assessor_two(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    submission=second,
                )

            recovered = ExternalPrognosticAppraisalImportWorkflow(workspace / "runs")
            compared = recovered.submit_assessor_two(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=second,
            )
            self.assertEqual(compared["comparison"]["status"], "AGREEMENT")

            original_append = recovered._events.append

            def fail_recheck_once(**kwargs: object) -> object:
                if kwargs["stage"] is RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED:
                    raise RuntimeError("simulated response loss after recheck write")
                return original_append(**kwargs)

            with (
                patch.object(recovered._events, "append", side_effect=fail_recheck_once),
                self.assertRaisesRegex(RuntimeError, "recheck write"),
            ):
                recovered.deterministic_recheck(
                    task_id=task_id,
                    workflow_id=workflow_id,
                )

            recovered = ExternalPrognosticAppraisalImportWorkflow(workspace / "runs")
            recovered.deterministic_recheck(task_id=task_id, workflow_id=workflow_id)
            recovered.submit_scientific_review(
                task_id=task_id,
                workflow_id=workflow_id,
                review=_review(),
            )
            original_append = recovered._events.append

            def fail_import_once(**kwargs: object) -> object:
                if kwargs["stage"] is RunStage.EXTERNAL_APPRAISAL_IMPORTED:
                    raise RuntimeError("simulated response loss after manifest write")
                return original_append(**kwargs)

            with (
                patch.object(recovered._events, "append", side_effect=fail_import_once),
                self.assertRaisesRegex(RuntimeError, "manifest write"),
            ):
                recovered.confirm_researcher_decision(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    decision=_decision(),
                )

            recovered = ExternalPrognosticAppraisalImportWorkflow(workspace / "runs")
            terminal = recovered.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=workflow_id,
                decision=_decision(),
            )
            self.assertEqual(terminal["status"], "APPROVED_EXTERNAL_APPRAISAL")

    def test_unclear_no_information_and_summary_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-unclear"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            first = _submission(prepared, snapshot, assessor_id="assessor-one")
            second = _submission(prepared, snapshot, assessor_id="assessor-two")
            for submission in (first, second):
                submission["slots"][0] = {
                    "slot_index": 1,
                    "judgement": "MODERATE",
                    "information_status": "PARTIAL_INFORMATION",
                    "evidence_spans": submission["slots"][0]["evidence_spans"],
                }
                submission["slots"][1] = {
                    "slot_index": 2,
                    "judgement": "UNCLEAR",
                    "information_status": "NO_REPORTED_INFORMATION",
                    "evidence_spans": [],
                }
            workflow.submit_assessor_one(task_id=task_id, workflow_id=workflow_id, submission=first)
            workflow.submit_assessor_two(
                task_id=task_id, workflow_id=workflow_id, submission=second
            )
            rechecked = workflow.deterministic_recheck(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            self.assertEqual(
                rechecked["external_appraisal_recheck"]["project_summary_judgement"],
                "UNCLEAR",
            )

    def test_stale_source_blocks_recheck(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-stale"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_assessor_one(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(prepared, snapshot, assessor_id="assessor-one"),
            )
            workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(prepared, snapshot, assessor_id="assessor-two"),
            )
            context = prepared["external_appraisal_context"]
            assert isinstance(context, dict)
            source_path = workspace / "runs" / context["source_section_snapshot"]["relative_path"]
            source_path.write_bytes(source_path.read_bytes() + b" ")
            with self.assertRaisesRegex(Exception, "integrity failed"):
                workflow.deterministic_recheck(task_id=task_id, workflow_id=workflow_id)

    def test_recheck_rebinds_assessor_stage_to_run_event(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-event-rebind"
            workflow, prepared, snapshot = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            workflow.submit_assessor_one(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(prepared, snapshot, assessor_id="assessor-one"),
            )
            workflow.submit_assessor_two(
                task_id=task_id,
                workflow_id=workflow_id,
                submission=_submission(prepared, snapshot, assessor_id="assessor-two"),
            )
            assessor_two_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / workflow_id
                / "external_assessor_two_submission.json"
            )
            assessor_two = json.loads(assessor_two_path.read_text(encoding="utf-8"))
            assessor_two["assessor_id"] = _opaque_id("actor", "assessor-one")
            assessor_two_path.write_text(
                json.dumps(
                    assessor_two,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "differs from its RunEvent",
            ):
                workflow.deterministic_recheck(
                    task_id=task_id,
                    workflow_id=workflow_id,
                )

    def test_exact_source_excerpt_with_method_marker_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-method-marker"
            workflow, prepared, snapshot = _prepare(
                workspace,
                task_id=task_id,
                text=(
                    "AR signaling in prostate cancer. signalling question text "
                    "must not enter an import Artifact."
                ),
            )
            submission = _submission(
                prepared,
                snapshot,
                assessor_id="assessor-one",
            )
            section = snapshot["sections"][0]
            marker_start = section["text"].index("signalling question")
            submission["slots"][0]["evidence_spans"] = [
                _span(
                    prepared,
                    snapshot,
                    span_id="span-method-marker",
                    start=marker_start,
                    end=marker_start + len("signalling question"),
                )
            ]
            with self.assertRaisesRegex(ExternalAppraisalImportError, "method-content markers"):
                workflow.submit_assessor_one(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    submission=submission,
                )

    def test_current_state_rejects_stage_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            task_id = "external-import-state-tamper"
            workflow, prepared, _ = _prepare(workspace, task_id=task_id)
            workflow_id = str(prepared["workflow_id"])
            context_path = (
                workspace
                / "runs"
                / task_id
                / "workflows"
                / workflow_id
                / "external_appraisal_context.json"
            )
            context_path.write_bytes(context_path.read_bytes() + b" ")
            with self.assertRaisesRegex(Exception, "differs from its RunEvent"):
                workflow.current_state(task_id=task_id, workflow_id=workflow_id)


if __name__ == "__main__":
    unittest.main()
