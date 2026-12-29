from __future__ import annotations

import copy
import hashlib
import subprocess
import sys
import unittest

from pca_research_agent.task_completion.coverage import _canonical_json_bytes
from pca_research_agent.task_completion.report_validation import (
    ResearchTaskReportSemanticError,
    ResearchTaskReportSemanticValidator,
    research_task_report_id,
)
from pca_research_agent.task_completion.report_writing import (
    _source_artifact_id,
    _writing_policy,
)

TASK_ID = "e2p-semantic-validator"
SCOPE_ID = "scope_aaaaaaaaaaaaaaaa"
SCOPE_B_ID = "scope_bbbbbbbbbbbbbbbb"
LINK_ID = "scope_record_link_aaaaaaaaaaaaaaaa"
LINK_B_ID = "scope_record_link_bbbbbbbbbbbbbbbb"
CLAIM_ID = "claim_record_aaaaaaaaaaaaaaaa"
CONTENT_ID = "combined_report_content_aaaaaaaaaaaaaaaa"
CITATION_ID = "combined_report_citation_aaaaaaaaaaaaaaaa"
DELIVERY_ID = "delivery_aaaaaaaaaaaaaaaa"
CAPTURED_AT = "2030-01-02T00:02:00+00:00"
GENERATED_AT = "2030-01-02T00:03:00+00:00"
SECTIONS = (
    "RESEARCH_QUESTION_AND_CONTEXT",
    "DELIVERY_SCOPE_AND_EXECUTION_COVERAGE",
    "LITERATURE_EVIDENCE",
    "DATA_COHORTS_AND_METHODS",
    "ANALYSIS_RESULTS_AND_SOURCE_DATA",
    "ADMITTED_INFERENCES_AND_UNTESTED_HYPOTHESES",
    "CONFLICTS_QC_AND_VALIDATION",
    "INCOMPLETE_FAILED_EXCLUDED_AND_UNANSWERED",
    "LIMITATIONS",
    "REPRODUCIBILITY_AND_PROVENANCE",
    "NEXT_RESEARCH_STEPS",
)


def _artifact(label: str) -> dict:
    digest = hashlib.sha256(label.encode()).hexdigest()
    return {
        "artifact_type": label,
        "relative_path": f"synthetic/{label}.json",
        "sha256": digest,
        "byte_size": 1,
        "media_type": "application/json",
    }


def _packet() -> dict:
    scope_artifact = _artifact("scope_evidence")
    delivery_artifact = _artifact("delivery_proof")
    scope_artifact_id = _source_artifact_id(scope_artifact)
    delivery_artifact_id = _source_artifact_id(delivery_artifact)
    source_artifacts = {
        "coverage_matrix_artifact": _artifact("coverage_matrix"),
        "coverage_matrix_artifact_index": _artifact("coverage_matrix_index"),
        "coverage_epoch_artifact": _artifact("coverage_epoch"),
        "coverage_epoch_artifact_index": _artifact("coverage_epoch_index"),
        "delivery_scope_contract_artifact": _artifact("delivery_scope_contract"),
        "delivery_scope_contract_artifact_index": _artifact("delivery_scope_index"),
        "delivery_scope_approval_artifact": _artifact("delivery_scope_approval"),
        "claim_ledger_artifact": _artifact("claim_ledger"),
        "e2m_manifest_artifact": _artifact("e2m_manifest"),
        "e2m_report_artifact": _artifact("e2m_report"),
    }
    packet = {
        "schema_version": "1.0.0",
        "report_writing_packet_id": "report_writing_packet_0000000000000000",
        "task_id": TASK_ID,
        "coverage_matrix_id": "coverage_matrix_aaaaaaaaaaaaaaaa",
        "coverage_epoch_id": "coverage_epoch_aaaaaaaaaaaaaaaa",
        "delivery_scope_contract_id": "delivery_scope_contract_aaaaaaaaaaaaaaaa",
        "delivery_scope_version": 1,
        "writing_mode": "COMPLETE_BODY",
        "source_artifacts": source_artifacts,
        "scope_source_catalog": [
            {
                "scope_item_id": SCOPE_ID,
                "question_node_id": "question-a",
                "question": "What does the admitted result show?",
                "priority": "REQUIRED",
                "disposition": "INCLUDED",
                "required_for_completion": True,
                "coverage_judgement": "SATISFIED",
                "scope_record_link_ids": [LINK_ID],
                "allowed_claim_record_ids": [CLAIM_ID],
                "allowed_content_unit_ids": [CONTENT_ID],
                "allowed_citation_ids": [CITATION_ID],
                "allowed_source_artifact_ids": [
                    scope_artifact_id,
                    delivery_artifact_id,
                ],
                "inclusion_or_exclusion_reason": "Approved required scope.",
                "required_capability_classes": ["SURVIVAL_ANALYSIS"],
                "required_delivery_item_ids": [DELIVERY_ID],
                "expected_record_bindings": [
                    {
                        "claim_record_type": "ANALYSIS_RESULT",
                        "producer_type": "WORK_NODE_COMPLETION",
                        "question_node_id": "question-a",
                        "required_min_count": 1,
                        "join_fields": [
                            "source_analysis_id",
                            "work_node_completion.analysis_id",
                        ],
                    }
                ],
                "researcher_confirmation_required": False,
                "work_node_context": [],
                "record_binding_context": [
                    {
                        "claim_record_type": "ANALYSIS_RESULT",
                        "producer_type": "WORK_NODE_COMPLETION",
                        "question_node_id": "question-a",
                        "required_min_count": 1,
                        "linked_record_ids": [CLAIM_ID],
                        "scope_record_link_ids": [LINK_ID],
                        "matched_count": 1,
                        "e2m_content_record_ids": [CLAIM_ID],
                        "judgement": "SATISFIED",
                        "reason_codes": [],
                        "next_actions": [],
                    }
                ],
                "coverage_reason_codes": [],
                "coverage_next_actions": [],
            }
        ],
        "claim_record_catalog": [
            {
                "claim_record_id": CLAIM_ID,
                "claim_record_type": "ANALYSIS_RESULT",
                "allowed_scope_item_ids": [SCOPE_ID],
                "scope_record_link_ids": [LINK_ID],
                "allowed_claim_strength": "ASSOCIATION_ONLY",
                "record": {
                    "record_id": CLAIM_ID,
                    "status": "ACTIVE",
                    "task_id": TASK_ID,
                    "claim_record_type": "ANALYSIS_RESULT",
                    "statement": "The admitted result reports an association.",
                    "scope": {"population": "research cohort"},
                    "source_artifacts": [scope_artifact],
                    "limitations": ["Single-cohort result."],
                    "association_only": True,
                    "causal_conclusion_authorized": False,
                    "clinical_utility_authorized": False,
                    "clinical_recommendation_authorized": False,
                },
            }
        ],
        "content_unit_catalog": [
            {
                "content_unit_id": CONTENT_ID,
                "claim_record_id": CLAIM_ID,
                "allowed_scope_item_ids": [SCOPE_ID],
                "content_unit": {
                    "content_unit_id": CONTENT_ID,
                    "section_id": "ANALYSIS_RESULTS",
                    "source_kind": "ANALYSIS",
                    "content_kind": "RESULT",
                    "text": "The cohort included 494 patients.",
                    "claim_record_id": CLAIM_ID,
                    "report_block_id": "analysis_block_a",
                    "source_artifacts": [scope_artifact],
                    "scientific_claim": True,
                },
            }
        ],
        "citation_catalog": [
            {
                "citation_id": CITATION_ID,
                "citation_marker": "[@A]",
                "claim_record_id": CLAIM_ID,
                "allowed_scope_item_ids": [SCOPE_ID],
                "citation": {
                    "citation_id": CITATION_ID,
                    "claim_record_id": CLAIM_ID,
                    "report_block_id": "analysis_block_a",
                    "pmid": "12345678",
                    "classification": "SUPPORTING",
                    "evidence_span_ids": ["span-a"],
                    "rationale": "Supports the admitted association.",
                    "source_artifacts": [scope_artifact],
                },
            }
        ],
        "source_artifact_catalog": sorted(
            [
                {
                    "source_artifact_id": scope_artifact_id,
                    "artifact_role": "SCOPE_EVIDENCE",
                    "allowed_scope_item_ids": [SCOPE_ID],
                    "source_claim_record_ids": [CLAIM_ID],
                    "artifact": scope_artifact,
                },
                {
                    "source_artifact_id": delivery_artifact_id,
                    "artifact_role": "DELIVERY_PROOF",
                    "allowed_scope_item_ids": [SCOPE_ID],
                    "source_claim_record_ids": [],
                    "artifact": delivery_artifact,
                },
            ],
            key=lambda item: item["source_artifact_id"],
        ),
        "delivery_context": [
            {
                "delivery_item_id": DELIVERY_ID,
                "delivery_key": "report",
                "delivery_type": "REPORT",
                "required_for_completion": True,
                "source_scope_item_ids": [SCOPE_ID],
                "artifact_assessments": [
                    {
                        "artifact_type": "delivery_proof",
                        "status": "PASS",
                        "source_artifact_ids": [delivery_artifact_id],
                        "reason_code": "EXACT_ARTIFACT_PRESENT",
                    }
                ],
                "validator_assessments": [],
                "review_outcome_assessment": {
                    "required_outcome": "APPROVED",
                    "status": "PASS",
                    "source_artifact_ids": [delivery_artifact_id],
                    "reason_code": "REVIEW_OUTCOME_MATCHED",
                },
                "criterion_assessments": [
                    {
                        "criterion_id": "criterion_aaaaaaaaaaaaaaaa",
                        "criterion_type": "ARTIFACT_PRESENT",
                        "target": "delivery_proof",
                        "status": "PASS",
                        "observed_value": True,
                        "reason_code": "CRITERION_SATISFIED",
                    }
                ],
                "human_acceptance_required": False,
                "judgement": "SATISFIED",
                "reason_codes": [],
                "next_actions": [],
            }
        ],
        "coverage_gaps": [],
        "required_coverage_gaps": [],
        "writing_mode_reason_codes": ["ALL_REQUIRED_SCOPE_AND_DELIVERY_SATISFIED"],
        "e2m_source_status": "CURRENT_LEDGER_MATCH",
        "writing_policy": _writing_policy(),
        "captured_at_utc": CAPTURED_AT,
        "permissions": {
            "can_propose_complete_body": True,
            "can_propose_partial_report": False,
            "can_mark_research_task_complete": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    identity_payload = {
        "task_id": packet["task_id"],
        "coverage_matrix_id": packet["coverage_matrix_id"],
        "coverage_matrix_sha256": source_artifacts["coverage_matrix_artifact"]["sha256"],
        "coverage_matrix_index_sha256": source_artifacts[
            "coverage_matrix_artifact_index"
        ]["sha256"],
        "writing_policy": packet["writing_policy"],
    }
    digest = hashlib.sha256(_canonical_json_bytes(identity_payload)).hexdigest()[:16]
    packet["report_writing_packet_id"] = f"report_writing_packet_{digest}"
    return packet


def _unit(position: int, section: str, *, artifact_id: str) -> dict:
    return {
        "narrative_unit_id": f"narrative_unit_{position:016x}",
        "section": section,
        "position": 1,
        "text": "The admitted source supports this scoped association.",
        "unit_role": "PARAPHRASE",
        "source_scope_item_ids": [SCOPE_ID],
        "source_scope_record_link_ids": [LINK_ID],
        "source_claim_record_ids": [CLAIM_ID],
        "source_content_unit_ids": [CONTENT_ID],
        "source_artifact_ids": [artifact_id],
        "allowed_claim_strength": "ASSOCIATION_ONLY",
        "scope": {
            "scope_item_ids": [SCOPE_ID],
            "claim_record_scopes": [
                {
                    "claim_record_id": CLAIM_ID,
                    "scope": {"population": "research cohort"},
                }
            ],
        },
        "numeric_token_trace": [],
        "citation_trace": [],
        "review_status": "PENDING_INDEPENDENT_REVIEW",
    }


def _report(packet: dict) -> dict:
    scope_artifact_id = next(
        item["source_artifact_id"]
        for item in packet["source_artifact_catalog"]
        if item["artifact_role"] == "SCOPE_EVIDENCE"
    )
    units = [
        _unit(position, section, artifact_id=scope_artifact_id)
        for position, section in enumerate(SECTIONS, start=1)
    ]
    report = {
        "schema_version": "1.0.0",
        "report_id": "research_task_report_0000000000000000",
        "report_version": 1,
        "task_id": TASK_ID,
        "report_kind": "SOURCE_BOUND_FULL_RESEARCH_TASK_REPORT",
        "body_status": "COMPLETE_BODY",
        "title": "Source-bound ResearchTask report",
        "generated_at_utc": GENERATED_AT,
        "generated_by": "CONTROLLED_E2P_RESEARCH_TASK_REPORT_WRITER_V0.1",
        "source_report_writing_packet_id": packet["report_writing_packet_id"],
        "source_coverage_matrix_id": packet["coverage_matrix_id"],
        "source_coverage_epoch_id": packet["coverage_epoch_id"],
        "source_delivery_scope_contract_id": packet["delivery_scope_contract_id"],
        "section_order": list(SECTIONS),
        "sections": [
            {
                "section_id": section,
                "position": position,
                "heading": section.replace("_", " ").title(),
                "narrative_unit_ids": [units[position - 1]["narrative_unit_id"]],
            }
            for position, section in enumerate(SECTIONS, start=1)
        ],
        "narrative_units": units,
        "abstract": None,
        "discussion": None,
        "conclusion": None,
        "coverage_gaps": [],
        "required_coverage_gaps": [],
        "writing_mode_reason_codes": ["ALL_REQUIRED_SCOPE_AND_DELIVERY_SATISFIED"],
        "e2m_source_status": "CURRENT_LEDGER_MATCH",
        "permissions": {
            "complete_body_generated": True,
            "can_proceed_to_task_completion_decision": False,
            "can_mark_research_task_complete": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    return _reidentify(report)


def _reidentify(report: dict) -> dict:
    report["report_id"] = research_task_report_id(report)
    return report


class ResearchTaskReportSemanticValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.packet = _packet()
        self.report = _report(self.packet)
        self.validator = ResearchTaskReportSemanticValidator()

    def test_valid_proposal_and_approved_final_have_deterministic_checks(self) -> None:
        first = self.validator.validate_proposal(report=self.report, packet=self.packet)
        repeated = self.validator.validate_proposal(report=self.report, packet=self.packet)
        self.assertEqual(first, repeated)
        self.assertEqual(first["status"], "PASS")
        self.assertEqual(len(first["checks"]), 14)
        self.assertEqual(
            first["report_writing_packet_sha256"],
            hashlib.sha256(_canonical_json_bytes(self.packet)).hexdigest(),
        )

        amended_packet = copy.deepcopy(self.packet)
        amended_packet["scope_source_catalog"][0][
            "inclusion_or_exclusion_reason"
        ] = "Approved required scope with an amended audit note."
        amended = self.validator.validate_proposal(
            report=self.report,
            packet=amended_packet,
        )
        self.assertNotEqual(
            amended["report_writing_packet_sha256"],
            first["report_writing_packet_sha256"],
        )
        self.assertNotEqual(amended["semantic_check_id"], first["semantic_check_id"])

        approved = copy.deepcopy(self.report)
        for unit in approved["narrative_units"]:
            unit["review_status"] = "APPROVED"
        _reidentify(approved)
        final = self.validator.validate_approved_final(
            report=approved,
            packet=self.packet,
        )
        self.assertEqual(final["validation_mode"], "APPROVED_FINAL")

        nonlexical = copy.deepcopy(self.report)
        for position, unit in enumerate(nonlexical["narrative_units"], start=1):
            unit["narrative_unit_id"] = f"narrative_unit_{20 - position:016x}"
            nonlexical["sections"][position - 1]["narrative_unit_ids"] = [
                unit["narrative_unit_id"]
            ]
        _reidentify(nonlexical)
        self.validator.validate_proposal(report=nonlexical, packet=self.packet)

    def test_report_identity_packet_state_and_section_bijection_fail_closed(self) -> None:
        forged = copy.deepcopy(self.report)
        forged["report_id"] = "research_task_report_ffffffffffffffff"
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "report ID"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        forged = copy.deepcopy(self.report)
        forged["coverage_gaps"] = ["invented-gap"]
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "coverage_gaps"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        forged = copy.deepcopy(self.report)
        forged["sections"][0]["narrative_unit_ids"] = [
            forged["narrative_units"][1]["narrative_unit_id"]
        ]
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "bijection"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

    def test_cross_scope_source_and_claim_scope_leakage_fail_closed(self) -> None:
        forged_packet = copy.deepcopy(self.packet)
        cited_artifact_id = self.report["narrative_units"][0]["source_artifact_ids"][0]
        next(
            item
            for item in forged_packet["source_artifact_catalog"]
            if item["source_artifact_id"] == cited_artifact_id
        )["allowed_scope_item_ids"] = ["scope_bbbbbbbbbbbbbbbb"]
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "every narrative scope"):
            self.validator.validate_proposal(report=self.report, packet=forged_packet)

        forged = copy.deepcopy(self.report)
        forged["narrative_units"][0]["scope"]["claim_record_scopes"][0]["scope"] = {
            "population": "another cohort"
        }
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "not exact"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        typed_packet = copy.deepcopy(self.packet)
        typed_packet["claim_record_catalog"][0]["record"]["scope"]["stage"] = 1
        typed_report = copy.deepcopy(self.report)
        typed_report["narrative_units"][0]["scope"]["claim_record_scopes"][0][
            "scope"
        ]["stage"] = True
        _reidentify(typed_report)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "not exact"):
            self.validator.validate_proposal(
                report=typed_report,
                packet=typed_packet,
            )

    def test_claim_strength_upgrade_and_unadmitted_synthesis_fail_closed(self) -> None:
        forged = copy.deepcopy(self.report)
        forged["narrative_units"][0][
            "allowed_claim_strength"
        ] = "EVIDENCE_CERTAINTY_BOUND"
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "claim strength"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        forged = copy.deepcopy(self.report)
        forged["narrative_units"][0]["unit_role"] = "SYNTHESIS"
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "admitted"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

    def test_delivery_proof_is_restricted_to_nonclaim_delivery_section(self) -> None:
        delivery_artifact_id = next(
            item["source_artifact_id"]
            for item in self.packet["source_artifact_catalog"]
            if item["artifact_role"] == "DELIVERY_PROOF"
        )
        forged = copy.deepcopy(self.report)
        unit = forged["narrative_units"][0]
        unit["unit_role"] = "METHOD"
        unit["source_artifact_ids"] = [delivery_artifact_id]
        unit["allowed_claim_strength"] = "NON_CLAIM"
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "delivery proof"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        allowed = copy.deepcopy(self.report)
        unit = allowed["narrative_units"][1]
        unit["unit_role"] = "METHOD"
        unit["source_artifact_ids"] = [delivery_artifact_id]
        unit["allowed_claim_strength"] = "NON_CLAIM"
        _reidentify(allowed)
        self.validator.validate_proposal(report=allowed, packet=self.packet)

    def test_every_numeric_token_requires_exact_pointer_and_value(self) -> None:
        forged = copy.deepcopy(self.report)
        unit = forged["narrative_units"][4]
        unit["text"] = "The cohort included 494 patients."
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "numeric tokens"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        traced = copy.deepcopy(forged)
        unit = traced["narrative_units"][4]
        start = unit["text"].index("494")
        unit["numeric_token_trace"] = [
            {
                "numeric_text": "494",
                "start": start,
                "end": start + 3,
                "source_object_type": "CONTENT_UNIT",
                "source_object_id": CONTENT_ID,
                "source_json_pointer": "/text",
                "source_value": "The cohort included 494 patients.",
            }
        ]
        _reidentify(traced)
        self.validator.validate_proposal(report=traced, packet=self.packet)

        substring = copy.deepcopy(traced)
        unit = substring["narrative_units"][4]
        unit["text"] = "The cohort included 49 patients."
        start = unit["text"].index("49")
        unit["numeric_token_trace"][0].update(
            {"numeric_text": "49", "start": start, "end": start + 2}
        )
        _reidentify(substring)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "numeric text"):
            self.validator.validate_proposal(
                report=substring,
                packet=self.packet,
            )

        traced["narrative_units"][4]["numeric_token_trace"][0][
            "source_json_pointer"
        ] = "/scientific_claim"
        _reidentify(traced)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "source value"):
            self.validator.validate_proposal(report=traced, packet=self.packet)

    def test_unit_suffixes_are_detected_and_percent_requires_explicit_source_unit(
        self,
    ) -> None:
        suffixed = copy.deepcopy(self.report)
        unit = suffixed["narrative_units"][4]
        unit["text"] = (
            "Median PSA fell from 12ng/mL to 4ng/mL and tumor volume dropped 3x."
        )
        _reidentify(suffixed)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "numeric tokens"):
            self.validator.validate_proposal(report=suffixed, packet=self.packet)

        percent_packet = copy.deepcopy(self.packet)
        percent_packet["claim_record_catalog"][0]["record"]["responder_count"] = 45
        percent = copy.deepcopy(self.report)
        unit = percent["narrative_units"][4]
        unit["text"] = "A response was reported for 45% of participants."
        start = unit["text"].index("45%")
        unit["numeric_token_trace"] = [
            {
                "numeric_text": "45%",
                "start": start,
                "end": start + 3,
                "source_object_type": "CLAIM_RECORD",
                "source_object_id": CLAIM_ID,
                "source_json_pointer": "/responder_count",
                "source_value": 45,
            }
        ]
        _reidentify(percent)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "numeric text"):
            self.validator.validate_proposal(report=percent, packet=percent_packet)

        percent_packet["content_unit_catalog"][0]["content_unit"][
            "text"
        ] = "A response was reported for 45% of participants."
        percent["narrative_units"][4]["numeric_token_trace"][0].update(
            {
                "source_object_type": "CONTENT_UNIT",
                "source_object_id": CONTENT_ID,
                "source_json_pointer": "/text",
                "source_value": "A response was reported for 45% of participants.",
            }
        )
        _reidentify(percent)
        self.validator.validate_proposal(report=percent, packet=percent_packet)

        for spaced_token in ("45 %", "45\t%", "45\n%"):
            count_packet = copy.deepcopy(self.packet)
            count_packet["claim_record_catalog"][0]["record"][
                "responder_count"
            ] = 45
            spaced = copy.deepcopy(self.report)
            unit = spaced["narrative_units"][4]
            unit["text"] = f"A response was reported for {spaced_token} of participants."
            start = unit["text"].index(spaced_token)
            unit["numeric_token_trace"] = [
                {
                    "numeric_text": spaced_token,
                    "start": start,
                    "end": start + len(spaced_token),
                    "source_object_type": "CLAIM_RECORD",
                    "source_object_id": CLAIM_ID,
                    "source_json_pointer": "/responder_count",
                    "source_value": 45,
                }
            ]
            _reidentify(spaced)
            with self.assertRaisesRegex(
                ResearchTaskReportSemanticError, "numeric text"
            ):
                self.validator.validate_proposal(
                    report=spaced,
                    packet=count_packet,
                )

            explicit_packet = copy.deepcopy(self.packet)
            explicit_packet["content_unit_catalog"][0]["content_unit"][
                "text"
            ] = unit["text"]
            unit["numeric_token_trace"][0].update(
                {
                    "source_object_type": "CONTENT_UNIT",
                    "source_object_id": CONTENT_ID,
                    "source_json_pointer": "/text",
                    "source_value": unit["text"],
                }
            )
            _reidentify(spaced)
            self.validator.validate_proposal(
                report=spaced,
                packet=explicit_packet,
            )

        for rate_token in ("45‰", "45‱", "45٪"):
            count_packet = copy.deepcopy(self.packet)
            count_packet["claim_record_catalog"][0]["record"][
                "responder_count"
            ] = 45
            rate_report = copy.deepcopy(self.report)
            unit = rate_report["narrative_units"][4]
            unit["text"] = f"The reported rate was {rate_token}."
            start = unit["text"].index(rate_token)
            unit["numeric_token_trace"] = [
                {
                    "numeric_text": rate_token,
                    "start": start,
                    "end": start + len(rate_token),
                    "source_object_type": "CLAIM_RECORD",
                    "source_object_id": CLAIM_ID,
                    "source_json_pointer": "/responder_count",
                    "source_value": 45,
                }
            ]
            _reidentify(rate_report)
            with self.assertRaisesRegex(
                ResearchTaskReportSemanticError, "numeric text"
            ):
                self.validator.validate_proposal(
                    report=rate_report,
                    packet=count_packet,
                )

            explicit_packet = copy.deepcopy(self.packet)
            explicit_packet["content_unit_catalog"][0]["content_unit"][
                "text"
            ] = unit["text"]
            unit["numeric_token_trace"][0].update(
                {
                    "source_object_type": "CONTENT_UNIT",
                    "source_object_id": CONTENT_ID,
                    "source_json_pointer": "/text",
                    "source_value": unit["text"],
                }
            )
            _reidentify(rate_report)
            self.validator.validate_proposal(
                report=rate_report,
                packet=explicit_packet,
            )

    def test_invisible_format_and_unexpected_control_characters_fail_closed(
        self,
    ) -> None:
        packet = copy.deepcopy(self.packet)
        packet["claim_record_catalog"][0]["record"]["responder_count"] = 45
        zero_width = copy.deepcopy(self.report)
        unit = zero_width["narrative_units"][4]
        unit["text"] = "A response was reported for 45\u200b% of participants."
        start = unit["text"].index("45")
        unit["numeric_token_trace"] = [
            {
                "numeric_text": "45",
                "start": start,
                "end": start + 2,
                "source_object_type": "CLAIM_RECORD",
                "source_object_id": CLAIM_ID,
                "source_json_pointer": "/responder_count",
                "source_value": 45,
            }
        ]
        _reidentify(zero_width)
        with self.assertRaisesRegex(
            ResearchTaskReportSemanticError, "unsupported control or format"
        ):
            self.validator.validate_proposal(report=zero_width, packet=packet)

        unsafe_source_packet = copy.deepcopy(self.packet)
        unsafe_source_text = "A response was reported for 45\u200b% of participants."
        unsafe_source_packet["content_unit_catalog"][0]["content_unit"][
            "text"
        ] = unsafe_source_text
        safe_report = copy.deepcopy(self.report)
        unit = safe_report["narrative_units"][4]
        unit["text"] = "A response was reported for 45% of participants."
        start = unit["text"].index("45%")
        unit["numeric_token_trace"] = [
            {
                "numeric_text": "45%",
                "start": start,
                "end": start + 3,
                "source_object_type": "CONTENT_UNIT",
                "source_object_id": CONTENT_ID,
                "source_json_pointer": "/text",
                "source_value": unsafe_source_text,
            }
        ]
        _reidentify(safe_report)
        with self.assertRaisesRegex(
            ResearchTaskReportSemanticError, "unsupported control or format"
        ):
            self.validator.validate_proposal(
                report=safe_report,
                packet=unsafe_source_packet,
            )

        split_number = copy.deepcopy(self.report)
        split_number["narrative_units"][4][
            "text"
        ] = "The cohort included 4\u200b94 participants."
        _reidentify(split_number)
        with self.assertRaisesRegex(
            ResearchTaskReportSemanticError, "unsupported control or format"
        ):
            self.validator.validate_proposal(
                report=split_number,
                packet=self.packet,
            )

        for compatibility_text in (
            "The reported rate was 45\u00a0%.",
            "The reported rate was 45\u202f%.",
            "The reported rate was 45\u2009%.",
            "The reported rate was 45％.",
        ):
            incompatible = copy.deepcopy(self.report)
            incompatible["narrative_units"][4]["text"] = compatibility_text
            _reidentify(incompatible)
            with self.assertRaisesRegex(
                ResearchTaskReportSemanticError, "unsupported compatibility"
            ):
                self.validator.validate_proposal(
                    report=incompatible,
                    packet=self.packet,
                )

        carriage_return = copy.deepcopy(self.report)
        carriage_return["narrative_units"][4][
            "text"
        ] = "The admitted source\rreports an association."
        _reidentify(carriage_return)
        with self.assertRaisesRegex(
            ResearchTaskReportSemanticError, "unsupported control or format"
        ):
            self.validator.validate_proposal(
                report=carriage_return,
                packet=self.packet,
            )

        allowed = copy.deepcopy(self.report)
        allowed["narrative_units"][4][
            "text"
        ] = "The admitted source\n\treports an association."
        _reidentify(allowed)
        self.validator.validate_proposal(report=allowed, packet=self.packet)

    def test_scientific_notation_is_one_token_and_gene_digits_are_not_numbers(self) -> None:
        packet = copy.deepcopy(self.packet)
        packet["claim_record_catalog"][0]["record"]["p_value"] = 1.93e-12
        report = copy.deepcopy(self.report)
        unit = report["narrative_units"][4]
        unit["text"] = "The TP53 association had P = 1.93 × 10^-12."
        token = "1.93 × 10^-12"
        start = unit["text"].index(token)
        unit["numeric_token_trace"] = [
            {
                "numeric_text": token,
                "start": start,
                "end": start + len(token),
                "source_object_type": "CLAIM_RECORD",
                "source_object_id": CLAIM_ID,
                "source_json_pointer": "/p_value",
                "source_value": 1.93e-12,
            }
        ]
        _reidentify(report)
        self.validator.validate_proposal(report=report, packet=packet)

    def test_every_citation_marker_requires_claim_scope_and_artifact(self) -> None:
        forged = copy.deepcopy(self.report)
        unit = forged["narrative_units"][2]
        unit["text"] = "The association was reported [@A]."
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "citation markers"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        traced = copy.deepcopy(forged)
        unit = traced["narrative_units"][2]
        start = unit["text"].index("[@A]")
        unit["citation_trace"] = [
            {
                "citation_marker": "[@A]",
                "start": start,
                "end": start + 4,
                "citation_id": CITATION_ID,
            }
        ]
        _reidentify(traced)
        self.validator.validate_proposal(report=traced, packet=self.packet)

        traced["narrative_units"][2]["source_artifact_ids"] = []
        _reidentify(traced)
        with self.assertRaises(ResearchTaskReportSemanticError):
            self.validator.validate_proposal(report=traced, packet=self.packet)

        unsupported = copy.deepcopy(self.report)
        unsupported["narrative_units"][2][
            "text"
        ] = "The association was reported [@Smith2020]."
        _reidentify(unsupported)
        with self.assertRaisesRegex(
            ResearchTaskReportSemanticError, "unsupported citation"
        ):
            self.validator.validate_proposal(
                report=unsupported,
                packet=self.packet,
            )

    def test_controlled_title_and_headings_cannot_carry_untraced_claims(self) -> None:
        forged = copy.deepcopy(self.report)
        forged["title"] = "PTEN loss causes metastasis: 21% reduction [@Z]"
        _reidentify(forged)
        with self.assertRaises(ResearchTaskReportSemanticError):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        forged = copy.deepcopy(self.report)
        forged["sections"][0]["heading"] = "PTEN loss causes metastasis"
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "heading"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

    def test_permissions_and_special_section_review_states_fail_closed(self) -> None:
        forged = copy.deepcopy(self.report)
        forged["permissions"]["complete_body_generated"] = False
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "permissions"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        forged = copy.deepcopy(self.report)
        special = copy.deepcopy(forged["narrative_units"][0])
        special["narrative_unit_id"] = "narrative_unit_ffffffffffffffff"
        special["section"] = "ABSTRACT"
        forged["abstract"] = {
            "section_kind": "ABSTRACT",
            "heading": "Abstract",
            "narrative_units": [special],
            "subgate_status": "APPROVED",
        }
        _reidentify(forged)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "subgate"):
            self.validator.validate_proposal(report=forged, packet=self.packet)

        allowed = copy.deepcopy(self.report)
        special = copy.deepcopy(allowed["narrative_units"][0])
        special["narrative_unit_id"] = "narrative_unit_eeeeeeeeeeeeeeee"
        special["section"] = "ABSTRACT"
        allowed["abstract"] = {
            "section_kind": "ABSTRACT",
            "heading": "Abstract",
            "narrative_units": [special],
            "subgate_status": "PENDING_INDEPENDENT_REVIEW",
        }
        _reidentify(allowed)
        self.validator.validate_proposal(report=allowed, packet=self.packet)

    def test_multiscope_authorization_is_intersection_not_union(self) -> None:
        packet = copy.deepcopy(self.packet)
        scope_b = copy.deepcopy(packet["scope_source_catalog"][0])
        scope_b.update(
            {
                "scope_item_id": SCOPE_B_ID,
                "question_node_id": "question-b",
                "question": "What does the second admitted scope show?",
                "scope_record_link_ids": [LINK_B_ID],
            }
        )
        scope_b["expected_record_bindings"][0]["question_node_id"] = "question-b"
        scope_b["record_binding_context"][0].update(
            {
                "question_node_id": "question-b",
                "scope_record_link_ids": [LINK_B_ID],
            }
        )
        packet["scope_source_catalog"].append(scope_b)
        claim = packet["claim_record_catalog"][0]
        claim["allowed_scope_item_ids"] = [SCOPE_ID, SCOPE_B_ID]
        claim["scope_record_link_ids"] = [LINK_ID, LINK_B_ID]
        packet["content_unit_catalog"][0]["allowed_scope_item_ids"] = [
            SCOPE_ID,
            SCOPE_B_ID,
        ]
        packet["citation_catalog"][0]["allowed_scope_item_ids"] = [
            SCOPE_ID,
            SCOPE_B_ID,
        ]
        for artifact in packet["source_artifact_catalog"]:
            artifact["allowed_scope_item_ids"] = [SCOPE_ID, SCOPE_B_ID]
        packet["delivery_context"][0]["source_scope_item_ids"] = [
            SCOPE_ID,
            SCOPE_B_ID,
        ]

        report = copy.deepcopy(self.report)
        for unit in report["narrative_units"]:
            unit["source_scope_item_ids"] = [SCOPE_ID, SCOPE_B_ID]
            unit["source_scope_record_link_ids"] = [LINK_ID, LINK_B_ID]
            unit["scope"]["scope_item_ids"] = [SCOPE_ID, SCOPE_B_ID]
        _reidentify(report)
        self.validator.validate_proposal(report=report, packet=packet)

        forged_packet = copy.deepcopy(packet)
        cited_artifact_id = report["narrative_units"][0]["source_artifact_ids"][0]
        next(
            item
            for item in forged_packet["source_artifact_catalog"]
            if item["source_artifact_id"] == cited_artifact_id
        )["allowed_scope_item_ids"] = [SCOPE_ID]
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "every narrative"):
            self.validator.validate_proposal(
                report=report,
                packet=forged_packet,
            )

    def test_admitted_inference_special_pointer_and_partial_paths(self) -> None:
        inference_packet = copy.deepcopy(self.packet)
        claim = inference_packet["claim_record_catalog"][0]
        claim["claim_record_type"] = "INFERENCE"
        claim["record"]["claim_record_type"] = "INFERENCE"
        inference_report = copy.deepcopy(self.report)
        inference_report["narrative_units"][5]["unit_role"] = "SYNTHESIS"
        _reidentify(inference_report)
        self.validator.validate_proposal(
            report=inference_report,
            packet=inference_packet,
        )

        pointer_packet = copy.deepcopy(self.packet)
        pointer_packet["claim_record_catalog"][0]["record"]["a/b"] = {"~value": 7}
        pointer_report = copy.deepcopy(self.report)
        unit = pointer_report["narrative_units"][4]
        unit["text"] = "The admitted source reports 7."
        start = unit["text"].index("7")
        unit["numeric_token_trace"] = [
            {
                "numeric_text": "7",
                "start": start,
                "end": start + 1,
                "source_object_type": "CLAIM_RECORD",
                "source_object_id": CLAIM_ID,
                "source_json_pointer": "/a~1b/~0value",
                "source_value": 7,
            }
        ]
        _reidentify(pointer_report)
        self.validator.validate_proposal(report=pointer_report, packet=pointer_packet)

        list_pointer_report = copy.deepcopy(self.report)
        unit = list_pointer_report["narrative_units"][4]
        unit["text"] = "The source Artifact has byte size 1."
        start = unit["text"].index("1")
        unit["numeric_token_trace"] = [
            {
                "numeric_text": "1",
                "start": start,
                "end": start + 1,
                "source_object_type": "CLAIM_RECORD",
                "source_object_id": CLAIM_ID,
                "source_json_pointer": "/source_artifacts/0/byte_size",
                "source_value": 1,
            }
        ]
        _reidentify(list_pointer_report)
        self.validator.validate_proposal(
            report=list_pointer_report,
            packet=pointer_packet,
        )

        empty_pointer_report = copy.deepcopy(list_pointer_report)
        empty_pointer_report["narrative_units"][4]["numeric_token_trace"][0].update(
            {
                "source_json_pointer": "",
                "source_value": pointer_packet["claim_record_catalog"][0]["record"],
            }
        )
        _reidentify(empty_pointer_report)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "numeric text"):
            self.validator.validate_proposal(
                report=empty_pointer_report,
                packet=pointer_packet,
            )

        pointer_unit = pointer_report["narrative_units"][4]
        pointer_unit["text"] = "The admitted source reports 1."
        bad_start = pointer_unit["text"].index("1")
        pointer_unit["numeric_token_trace"][0].update(
            {
                "numeric_text": "1",
                "start": bad_start,
                "end": bad_start + 1,
                "source_json_pointer": "/source_artifacts/²",
                "source_value": 1,
            }
        )
        _reidentify(pointer_report)
        with self.assertRaisesRegex(ResearchTaskReportSemanticError, "index"):
            self.validator.validate_proposal(
                report=pointer_report,
                packet=pointer_packet,
            )

        partial_packet = copy.deepcopy(self.packet)
        partial_packet.update(
            {
                "writing_mode": "PARTIAL",
                "coverage_gaps": [SCOPE_ID],
                "required_coverage_gaps": [SCOPE_ID],
                "writing_mode_reason_codes": [
                    "REQUIRED_SCOPE_OR_DELIVERY_NOT_SATISFIED"
                ],
            }
        )
        partial_packet["permissions"].update(
            {
                "can_propose_complete_body": False,
                "can_propose_partial_report": True,
            }
        )
        partial_report = copy.deepcopy(self.report)
        partial_report.update(
            {
                "body_status": "PARTIAL",
                "coverage_gaps": [SCOPE_ID],
                "required_coverage_gaps": [SCOPE_ID],
                "writing_mode_reason_codes": [
                    "REQUIRED_SCOPE_OR_DELIVERY_NOT_SATISFIED"
                ],
            }
        )
        partial_report["permissions"]["complete_body_generated"] = False
        _reidentify(partial_report)
        self.validator.validate_proposal(
            report=partial_report,
            packet=partial_packet,
        )

    def test_package_exports_are_importable_in_a_fresh_interpreter(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from pca_research_agent.task_completion import "
                    "DeliveryScopeApprovalError, ResearchTaskReportSemanticValidator; "
                    "from pca_research_agent.planning import ResearchPlanGraph; "
                    "print(DeliveryScopeApprovalError.__name__, "
                    "ResearchTaskReportSemanticValidator.__name__, "
                    "ResearchPlanGraph.__name__)"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            completed.stdout.strip(),
            (
                "DeliveryScopeApprovalError ResearchTaskReportSemanticValidator "
                "ResearchPlanGraph"
            ),
        )


if __name__ == "__main__":
    unittest.main()
