"""Append-only events for the first evidence-screening workflow."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
WORKFLOW_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$")


class RunStage(StrEnum):
    CITATION_VERIFIED = "CITATION_VERIFIED"
    ABSTRACT_FETCHED = "ABSTRACT_FETCHED"
    RELEVANCE_PROPOSED = "RELEVANCE_PROPOSED"
    DETERMINISTIC_CHECKED = "DETERMINISTIC_CHECKED"
    SCIENTIFIC_REVIEWED = "SCIENTIFIC_REVIEWED"
    RELEVANCE_APPROVED = "RELEVANCE_APPROVED"
    EXPLICIT_CLAIM_PROPOSED = "EXPLICIT_CLAIM_PROPOSED"
    EXPLICIT_CLAIM_CHECKED = "EXPLICIT_CLAIM_CHECKED"
    EXPLICIT_CLAIM_REVIEWED = "EXPLICIT_CLAIM_REVIEWED"
    EXPLICIT_CLAIM_APPROVED = "EXPLICIT_CLAIM_APPROVED"
    CLAIM_DIRECTION_PROPOSED = "CLAIM_DIRECTION_PROPOSED"
    CLAIM_DIRECTION_CHECKED = "CLAIM_DIRECTION_CHECKED"
    CLAIM_DIRECTION_REVIEWED = "CLAIM_DIRECTION_REVIEWED"
    CLAIM_DIRECTION_APPROVED = "CLAIM_DIRECTION_APPROVED"
    EVIDENCE_APPRAISAL_PROPOSED = "EVIDENCE_APPRAISAL_PROPOSED"
    EVIDENCE_APPRAISAL_CHECKED = "EVIDENCE_APPRAISAL_CHECKED"
    EVIDENCE_APPRAISAL_REVIEWED = "EVIDENCE_APPRAISAL_REVIEWED"
    EVIDENCE_APPRAISAL_APPROVED = "EVIDENCE_APPRAISAL_APPROVED"
    FULL_TEXT_DISCOVERY_COMPLETED = "FULL_TEXT_DISCOVERY_COMPLETED"
    FULL_TEXT_ACQUISITION_COMPLETED = "FULL_TEXT_ACQUISITION_COMPLETED"
    METHOD_RESOLUTION_COMPLETED = "METHOD_RESOLUTION_COMPLETED"
    FULL_TEXT_METHOD_APPROVED = "FULL_TEXT_METHOD_APPROVED"
    METHOD_MATERIAL_CATALOG_SNAPSHOTTED = "METHOD_MATERIAL_CATALOG_SNAPSHOTTED"
    METHOD_MATERIAL_RESOLUTION_COMPLETED = "METHOD_MATERIAL_RESOLUTION_COMPLETED"
    METHOD_MATERIALS_APPROVED = "METHOD_MATERIALS_APPROVED"
    APPRAISAL_SECTIONS_SELECTED = "APPRAISAL_SECTIONS_SELECTED"
    APPRAISAL_DOSSIER_PROPOSED = "APPRAISAL_DOSSIER_PROPOSED"
    APPRAISAL_DOSSIER_CHECKED = "APPRAISAL_DOSSIER_CHECKED"
    APPRAISAL_DOSSIER_REVIEWED = "APPRAISAL_DOSSIER_REVIEWED"
    RESEARCHER_TARGET_DECIDED = "RESEARCHER_TARGET_DECIDED"
    APPRAISAL_TARGET_APPROVED = "APPRAISAL_TARGET_APPROVED"
    DOMAIN_SECTIONS_SELECTED = "DOMAIN_SECTIONS_SELECTED"
    DOMAIN_ASSESSOR_ONE_SUBMITTED = "DOMAIN_ASSESSOR_ONE_SUBMITTED"
    DOMAIN_ASSESSOR_ONE_CHECKED = "DOMAIN_ASSESSOR_ONE_CHECKED"
    DOMAIN_ASSESSOR_TWO_SUBMITTED = "DOMAIN_ASSESSOR_TWO_SUBMITTED"
    DOMAIN_COMPARISON_COMPLETED = "DOMAIN_COMPARISON_COMPLETED"
    DOMAIN_DRAFTS_APPROVED = "DOMAIN_DRAFTS_APPROVED"
    DOMAIN_ADJUDICATION_PROPOSED = "DOMAIN_ADJUDICATION_PROPOSED"
    DOMAIN_ADJUDICATION_CHECKED = "DOMAIN_ADJUDICATION_CHECKED"
    RESEARCHER_ADJUDICATION_DECIDED = "RESEARCHER_ADJUDICATION_DECIDED"
    DOMAIN_ADJUDICATION_APPROVED = "DOMAIN_ADJUDICATION_APPROVED"
    BODY_EVIDENCE_ASSEMBLY_PROPOSED = "BODY_EVIDENCE_ASSEMBLY_PROPOSED"
    BODY_EVIDENCE_ASSEMBLY_CHECKED = "BODY_EVIDENCE_ASSEMBLY_CHECKED"
    BODY_EVIDENCE_ASSEMBLY_REVIEWED = "BODY_EVIDENCE_ASSEMBLY_REVIEWED"
    RESEARCHER_BODY_EVIDENCE_DECIDED = "RESEARCHER_BODY_EVIDENCE_DECIDED"
    BODY_EVIDENCE_ASSEMBLY_APPROVED = "BODY_EVIDENCE_ASSEMBLY_APPROVED"
    EVIDENCE_SYNTHESIS_EXECUTED = "EVIDENCE_SYNTHESIS_EXECUTED"
    SYNTHESIS_INTERPRETATION_PROPOSED = "SYNTHESIS_INTERPRETATION_PROPOSED"
    SYNTHESIS_INTERPRETATION_CHECKED = "SYNTHESIS_INTERPRETATION_CHECKED"
    SYNTHESIS_REVIEWED = "SYNTHESIS_REVIEWED"
    RESEARCHER_SYNTHESIS_DECIDED = "RESEARCHER_SYNTHESIS_DECIDED"
    EVIDENCE_SYNTHESIS_APPROVED = "EVIDENCE_SYNTHESIS_APPROVED"
    CERTAINTY_ASSESSMENT_PROPOSED = "CERTAINTY_ASSESSMENT_PROPOSED"
    CERTAINTY_ASSESSMENT_CHECKED = "CERTAINTY_ASSESSMENT_CHECKED"
    CERTAINTY_ASSESSMENT_REVIEWED = "CERTAINTY_ASSESSMENT_REVIEWED"
    RESEARCHER_CERTAINTY_DECIDED = "RESEARCHER_CERTAINTY_DECIDED"
    CERTAINTY_ASSESSMENT_APPROVED = "CERTAINTY_ASSESSMENT_APPROVED"
    CLAIM_ADMISSION_PROPOSED = "CLAIM_ADMISSION_PROPOSED"
    CLAIM_ADMISSION_CHECKED = "CLAIM_ADMISSION_CHECKED"
    CLAIM_ADMISSION_REVIEWED = "CLAIM_ADMISSION_REVIEWED"
    RESEARCHER_CLAIM_ADMISSION_DECIDED = "RESEARCHER_CLAIM_ADMISSION_DECIDED"
    ANALYSIS_RESULT_SOURCE_VERIFIED = "ANALYSIS_RESULT_SOURCE_VERIFIED"
    ANALYSIS_RESULT_CLAIM_PROPOSED = "ANALYSIS_RESULT_CLAIM_PROPOSED"
    ANALYSIS_RESULT_ADMISSION_CHECKED = "ANALYSIS_RESULT_ADMISSION_CHECKED"
    ANALYSIS_RESULT_ADMISSION_REVIEWED = "ANALYSIS_RESULT_ADMISSION_REVIEWED"
    RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED = "RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED"
    ANALYSIS_RESULT_LEDGER_SNAPSHOT_VERIFIED = "ANALYSIS_RESULT_LEDGER_SNAPSHOT_VERIFIED"
    ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED = "ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED"
    ANALYSIS_RESULT_REPORT_BLOCK_CHECKED = "ANALYSIS_RESULT_REPORT_BLOCK_CHECKED"
    ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED = "ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED"
    RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED = (
        "RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED"
    )
    CLAIM_LEDGER_SNAPSHOT_VERIFIED = "CLAIM_LEDGER_SNAPSHOT_VERIFIED"
    REPORT_EVIDENCE_BLOCK_PROPOSED = "REPORT_EVIDENCE_BLOCK_PROPOSED"
    REPORT_EVIDENCE_BLOCK_CHECKED = "REPORT_EVIDENCE_BLOCK_CHECKED"
    REPORT_EVIDENCE_BLOCK_REVIEWED = "REPORT_EVIDENCE_BLOCK_REVIEWED"
    RESEARCHER_REPORT_EVIDENCE_DECIDED = "RESEARCHER_REPORT_EVIDENCE_DECIDED"
    REPORT_ASSEMBLY_SOURCES_VERIFIED = "REPORT_ASSEMBLY_SOURCES_VERIFIED"
    RESEARCH_REPORT_DRAFT_PROPOSED = "RESEARCH_REPORT_DRAFT_PROPOSED"
    RESEARCH_REPORT_DRAFT_CHECKED = "RESEARCH_REPORT_DRAFT_CHECKED"
    RESEARCH_REPORT_REVIEWED = "RESEARCH_REPORT_REVIEWED"
    RESEARCHER_RESEARCH_REPORT_DECIDED = "RESEARCHER_RESEARCH_REPORT_DECIDED"
    COMBINED_REPORT_ASSEMBLY_SOURCES_VERIFIED = "COMBINED_REPORT_ASSEMBLY_SOURCES_VERIFIED"
    COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED = "COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED"
    COMBINED_RESEARCH_REPORT_DRAFT_CHECKED = "COMBINED_RESEARCH_REPORT_DRAFT_CHECKED"
    COMBINED_RESEARCH_REPORT_REVIEWED = "COMBINED_RESEARCH_REPORT_REVIEWED"
    RESEARCHER_COMBINED_RESEARCH_REPORT_DECIDED = "RESEARCHER_COMBINED_RESEARCH_REPORT_DECIDED"
    CROSS_SOURCE_REPORT_VERIFIED = "CROSS_SOURCE_REPORT_VERIFIED"
    CROSS_SOURCE_INFERENCE_PROPOSED = "CROSS_SOURCE_INFERENCE_PROPOSED"
    CROSS_SOURCE_INFERENCE_CHECKED = "CROSS_SOURCE_INFERENCE_CHECKED"
    CROSS_SOURCE_INFERENCE_REVIEWED = "CROSS_SOURCE_INFERENCE_REVIEWED"
    RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED = "RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED"
    INFERENCE_HYPOTHESIS_LEDGER_SNAPSHOT_VERIFIED = "INFERENCE_HYPOTHESIS_LEDGER_SNAPSHOT_VERIFIED"
    INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED = "INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED"
    INFERENCE_HYPOTHESIS_REPORT_BLOCK_CHECKED = "INFERENCE_HYPOTHESIS_REPORT_BLOCK_CHECKED"
    INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEWED = "INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEWED"
    RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECIDED = (
        "RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECIDED"
    )
    INTEGRATED_REPORT_ASSEMBLY_SOURCES_VERIFIED = "INTEGRATED_REPORT_ASSEMBLY_SOURCES_VERIFIED"
    INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED = "INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED"
    INTEGRATED_RESEARCH_REPORT_DRAFT_CHECKED = "INTEGRATED_RESEARCH_REPORT_DRAFT_CHECKED"
    INTEGRATED_RESEARCH_REPORT_REVIEWED = "INTEGRATED_RESEARCH_REPORT_REVIEWED"
    RESEARCHER_INTEGRATED_RESEARCH_REPORT_DECIDED = "RESEARCHER_INTEGRATED_RESEARCH_REPORT_DECIDED"
    DELIVERY_SCOPE_SOURCES_VERIFIED = "DELIVERY_SCOPE_SOURCES_VERIFIED"
    DELIVERY_SCOPE_PROPOSED = "DELIVERY_SCOPE_PROPOSED"
    DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED = "DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED"
    DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED = "DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED"
    RESEARCHER_DELIVERY_SCOPE_DECIDED = "RESEARCHER_DELIVERY_SCOPE_DECIDED"
    REPORT_WRITING_INPUTS_VERIFIED = "REPORT_WRITING_INPUTS_VERIFIED"
    FULL_RESEARCH_TASK_REPORT_PROPOSED = "FULL_RESEARCH_TASK_REPORT_PROPOSED"
    FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED = (
        "FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED"
    )
    FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED = (
        "FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED"
    )
    RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED = "RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED"
    RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED = "RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED"
    RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED = "RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED"
    RESEARCH_TASK_COMPLETED = "RESEARCH_TASK_COMPLETED"
    RESEARCH_TASK_PARTIAL = "RESEARCH_TASK_PARTIAL"
    RESEARCH_TASK_FAILED = "RESEARCH_TASK_FAILED"
    RESEARCH_TASK_CANCELLED = "RESEARCH_TASK_CANCELLED"
    EXTERNAL_APPRAISAL_CONTEXT_PREPARED = "EXTERNAL_APPRAISAL_CONTEXT_PREPARED"
    EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED = "EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED"
    EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED = "EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED"
    EXTERNAL_APPRAISAL_COMPARED = "EXTERNAL_APPRAISAL_COMPARED"
    EXTERNAL_APPRAISAL_ADJUDICATED = "EXTERNAL_APPRAISAL_ADJUDICATED"
    EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED = (
        "EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED"
    )
    EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED = "EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED"
    EXTERNAL_APPRAISAL_RESEARCHER_DECIDED = "EXTERNAL_APPRAISAL_RESEARCHER_DECIDED"
    EXTERNAL_APPRAISAL_IMPORTED = "EXTERNAL_APPRAISAL_IMPORTED"
    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"


class RunEventOutcome(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"


class RunStatus(StrEnum):
    ACTIVE = "ACTIVE"
    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    EXTERNAL_APPRAISAL_IMPORTED = "EXTERNAL_APPRAISAL_IMPORTED"


_NEXT_PASS_STAGES: dict[RunStage | None, frozenset[RunStage]] = {
    None: frozenset(
        {
            RunStage.CITATION_VERIFIED,
            RunStage.RELEVANCE_APPROVED,
            RunStage.EXPLICIT_CLAIM_APPROVED,
            RunStage.CLAIM_DIRECTION_APPROVED,
            RunStage.EVIDENCE_APPRAISAL_APPROVED,
            RunStage.FULL_TEXT_METHOD_APPROVED,
            RunStage.METHOD_MATERIALS_APPROVED,
            RunStage.APPRAISAL_TARGET_APPROVED,
            RunStage.DOMAIN_DRAFTS_APPROVED,
            RunStage.DOMAIN_ADJUDICATION_APPROVED,
            RunStage.BODY_EVIDENCE_ASSEMBLY_APPROVED,
            RunStage.EVIDENCE_SYNTHESIS_APPROVED,
            RunStage.CERTAINTY_ASSESSMENT_APPROVED,
            RunStage.CLAIM_LEDGER_SNAPSHOT_VERIFIED,
            RunStage.REPORT_ASSEMBLY_SOURCES_VERIFIED,
            RunStage.ANALYSIS_RESULT_SOURCE_VERIFIED,
            RunStage.ANALYSIS_RESULT_LEDGER_SNAPSHOT_VERIFIED,
            RunStage.COMBINED_REPORT_ASSEMBLY_SOURCES_VERIFIED,
            RunStage.CROSS_SOURCE_REPORT_VERIFIED,
            RunStage.INFERENCE_HYPOTHESIS_LEDGER_SNAPSHOT_VERIFIED,
            RunStage.INTEGRATED_REPORT_ASSEMBLY_SOURCES_VERIFIED,
            RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED,
            RunStage.REPORT_WRITING_INPUTS_VERIFIED,
            RunStage.RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED,
            RunStage.EXTERNAL_APPRAISAL_CONTEXT_PREPARED,
        }
    ),
    RunStage.CITATION_VERIFIED: frozenset({RunStage.ABSTRACT_FETCHED}),
    RunStage.ABSTRACT_FETCHED: frozenset({RunStage.RELEVANCE_PROPOSED}),
    RunStage.RELEVANCE_PROPOSED: frozenset({RunStage.DETERMINISTIC_CHECKED}),
    RunStage.DETERMINISTIC_CHECKED: frozenset({RunStage.SCIENTIFIC_REVIEWED}),
    RunStage.SCIENTIFIC_REVIEWED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.RELEVANCE_APPROVED: frozenset(
        {
            RunStage.EXPLICIT_CLAIM_PROPOSED,
            # Legacy direction workflows remain replayable but new product entry
            # requires an EXPLICIT_CLAIM_APPROVED source.
            RunStage.CLAIM_DIRECTION_PROPOSED,
        }
    ),
    RunStage.EXPLICIT_CLAIM_PROPOSED: frozenset({RunStage.EXPLICIT_CLAIM_CHECKED}),
    RunStage.EXPLICIT_CLAIM_CHECKED: frozenset({RunStage.EXPLICIT_CLAIM_REVIEWED}),
    RunStage.EXPLICIT_CLAIM_REVIEWED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.EXPLICIT_CLAIM_APPROVED: frozenset({RunStage.CLAIM_DIRECTION_PROPOSED}),
    RunStage.CLAIM_DIRECTION_PROPOSED: frozenset({RunStage.CLAIM_DIRECTION_CHECKED}),
    RunStage.CLAIM_DIRECTION_CHECKED: frozenset({RunStage.CLAIM_DIRECTION_REVIEWED}),
    RunStage.CLAIM_DIRECTION_REVIEWED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.CLAIM_DIRECTION_APPROVED: frozenset({RunStage.EVIDENCE_APPRAISAL_PROPOSED}),
    RunStage.EVIDENCE_APPRAISAL_PROPOSED: frozenset({RunStage.EVIDENCE_APPRAISAL_CHECKED}),
    RunStage.EVIDENCE_APPRAISAL_CHECKED: frozenset({RunStage.EVIDENCE_APPRAISAL_REVIEWED}),
    RunStage.EVIDENCE_APPRAISAL_REVIEWED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.EVIDENCE_APPRAISAL_APPROVED: frozenset({RunStage.FULL_TEXT_DISCOVERY_COMPLETED}),
    RunStage.FULL_TEXT_DISCOVERY_COMPLETED: frozenset({RunStage.FULL_TEXT_ACQUISITION_COMPLETED}),
    RunStage.FULL_TEXT_ACQUISITION_COMPLETED: frozenset({RunStage.METHOD_RESOLUTION_COMPLETED}),
    RunStage.METHOD_RESOLUTION_COMPLETED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.FULL_TEXT_METHOD_APPROVED: frozenset({RunStage.METHOD_MATERIAL_CATALOG_SNAPSHOTTED}),
    RunStage.METHOD_MATERIAL_CATALOG_SNAPSHOTTED: frozenset(
        {RunStage.METHOD_MATERIAL_RESOLUTION_COMPLETED}
    ),
    RunStage.METHOD_MATERIAL_RESOLUTION_COMPLETED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.METHOD_MATERIALS_APPROVED: frozenset({RunStage.APPRAISAL_SECTIONS_SELECTED}),
    RunStage.APPRAISAL_SECTIONS_SELECTED: frozenset({RunStage.APPRAISAL_DOSSIER_PROPOSED}),
    RunStage.APPRAISAL_DOSSIER_PROPOSED: frozenset({RunStage.APPRAISAL_DOSSIER_CHECKED}),
    RunStage.APPRAISAL_DOSSIER_CHECKED: frozenset({RunStage.APPRAISAL_DOSSIER_REVIEWED}),
    RunStage.APPRAISAL_DOSSIER_REVIEWED: frozenset(
        {
            RunStage.RESEARCHER_TARGET_DECIDED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.RESEARCHER_TARGET_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.APPRAISAL_TARGET_APPROVED: frozenset({RunStage.DOMAIN_SECTIONS_SELECTED}),
    RunStage.DOMAIN_SECTIONS_SELECTED: frozenset({RunStage.DOMAIN_ASSESSOR_ONE_SUBMITTED}),
    RunStage.DOMAIN_ASSESSOR_ONE_SUBMITTED: frozenset({RunStage.DOMAIN_ASSESSOR_ONE_CHECKED}),
    RunStage.DOMAIN_ASSESSOR_ONE_CHECKED: frozenset({RunStage.DOMAIN_ASSESSOR_TWO_SUBMITTED}),
    RunStage.DOMAIN_ASSESSOR_TWO_SUBMITTED: frozenset({RunStage.DOMAIN_COMPARISON_COMPLETED}),
    RunStage.DOMAIN_COMPARISON_COMPLETED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.DOMAIN_DRAFTS_APPROVED: frozenset({RunStage.DOMAIN_ADJUDICATION_PROPOSED}),
    RunStage.DOMAIN_ADJUDICATION_PROPOSED: frozenset({RunStage.DOMAIN_ADJUDICATION_CHECKED}),
    RunStage.DOMAIN_ADJUDICATION_CHECKED: frozenset({RunStage.RESEARCHER_ADJUDICATION_DECIDED}),
    RunStage.RESEARCHER_ADJUDICATION_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.DOMAIN_ADJUDICATION_APPROVED: frozenset({RunStage.BODY_EVIDENCE_ASSEMBLY_PROPOSED}),
    RunStage.BODY_EVIDENCE_ASSEMBLY_PROPOSED: frozenset({RunStage.BODY_EVIDENCE_ASSEMBLY_CHECKED}),
    RunStage.BODY_EVIDENCE_ASSEMBLY_CHECKED: frozenset({RunStage.BODY_EVIDENCE_ASSEMBLY_REVIEWED}),
    RunStage.BODY_EVIDENCE_ASSEMBLY_REVIEWED: frozenset(
        {RunStage.RESEARCHER_BODY_EVIDENCE_DECIDED}
    ),
    RunStage.RESEARCHER_BODY_EVIDENCE_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.BODY_EVIDENCE_ASSEMBLY_APPROVED: frozenset({RunStage.EVIDENCE_SYNTHESIS_EXECUTED}),
    RunStage.EVIDENCE_SYNTHESIS_EXECUTED: frozenset({RunStage.SYNTHESIS_INTERPRETATION_PROPOSED}),
    RunStage.SYNTHESIS_INTERPRETATION_PROPOSED: frozenset(
        {RunStage.SYNTHESIS_INTERPRETATION_CHECKED}
    ),
    RunStage.SYNTHESIS_INTERPRETATION_CHECKED: frozenset({RunStage.SYNTHESIS_REVIEWED}),
    RunStage.SYNTHESIS_REVIEWED: frozenset({RunStage.RESEARCHER_SYNTHESIS_DECIDED}),
    RunStage.RESEARCHER_SYNTHESIS_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.EVIDENCE_SYNTHESIS_APPROVED: frozenset({RunStage.CERTAINTY_ASSESSMENT_PROPOSED}),
    RunStage.CERTAINTY_ASSESSMENT_PROPOSED: frozenset({RunStage.CERTAINTY_ASSESSMENT_CHECKED}),
    RunStage.CERTAINTY_ASSESSMENT_CHECKED: frozenset({RunStage.CERTAINTY_ASSESSMENT_REVIEWED}),
    RunStage.CERTAINTY_ASSESSMENT_REVIEWED: frozenset({RunStage.RESEARCHER_CERTAINTY_DECIDED}),
    RunStage.RESEARCHER_CERTAINTY_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.CERTAINTY_ASSESSMENT_APPROVED: frozenset({RunStage.CLAIM_ADMISSION_PROPOSED}),
    RunStage.CLAIM_ADMISSION_PROPOSED: frozenset({RunStage.CLAIM_ADMISSION_CHECKED}),
    RunStage.CLAIM_ADMISSION_CHECKED: frozenset({RunStage.CLAIM_ADMISSION_REVIEWED}),
    RunStage.CLAIM_ADMISSION_REVIEWED: frozenset({RunStage.RESEARCHER_CLAIM_ADMISSION_DECIDED}),
    RunStage.RESEARCHER_CLAIM_ADMISSION_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.ANALYSIS_RESULT_SOURCE_VERIFIED: frozenset({RunStage.ANALYSIS_RESULT_CLAIM_PROPOSED}),
    RunStage.ANALYSIS_RESULT_CLAIM_PROPOSED: frozenset(
        {RunStage.ANALYSIS_RESULT_ADMISSION_CHECKED}
    ),
    RunStage.ANALYSIS_RESULT_ADMISSION_CHECKED: frozenset(
        {RunStage.ANALYSIS_RESULT_ADMISSION_REVIEWED}
    ),
    RunStage.ANALYSIS_RESULT_ADMISSION_REVIEWED: frozenset(
        {RunStage.RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED}
    ),
    RunStage.RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.ANALYSIS_RESULT_LEDGER_SNAPSHOT_VERIFIED: frozenset(
        {RunStage.ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED}
    ),
    RunStage.ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED: frozenset(
        {RunStage.ANALYSIS_RESULT_REPORT_BLOCK_CHECKED}
    ),
    RunStage.ANALYSIS_RESULT_REPORT_BLOCK_CHECKED: frozenset(
        {RunStage.ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED}
    ),
    RunStage.ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED: frozenset(
        {RunStage.RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED}
    ),
    RunStage.RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.CLAIM_LEDGER_SNAPSHOT_VERIFIED: frozenset({RunStage.REPORT_EVIDENCE_BLOCK_PROPOSED}),
    RunStage.REPORT_EVIDENCE_BLOCK_PROPOSED: frozenset({RunStage.REPORT_EVIDENCE_BLOCK_CHECKED}),
    RunStage.REPORT_EVIDENCE_BLOCK_CHECKED: frozenset({RunStage.REPORT_EVIDENCE_BLOCK_REVIEWED}),
    RunStage.REPORT_EVIDENCE_BLOCK_REVIEWED: frozenset(
        {RunStage.RESEARCHER_REPORT_EVIDENCE_DECIDED}
    ),
    RunStage.RESEARCHER_REPORT_EVIDENCE_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.REPORT_ASSEMBLY_SOURCES_VERIFIED: frozenset({RunStage.RESEARCH_REPORT_DRAFT_PROPOSED}),
    RunStage.RESEARCH_REPORT_DRAFT_PROPOSED: frozenset({RunStage.RESEARCH_REPORT_DRAFT_CHECKED}),
    RunStage.RESEARCH_REPORT_DRAFT_CHECKED: frozenset({RunStage.RESEARCH_REPORT_REVIEWED}),
    RunStage.RESEARCH_REPORT_REVIEWED: frozenset({RunStage.RESEARCHER_RESEARCH_REPORT_DECIDED}),
    RunStage.RESEARCHER_RESEARCH_REPORT_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.COMBINED_REPORT_ASSEMBLY_SOURCES_VERIFIED: frozenset(
        {RunStage.COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED}
    ),
    RunStage.COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED: frozenset(
        {RunStage.COMBINED_RESEARCH_REPORT_DRAFT_CHECKED}
    ),
    RunStage.COMBINED_RESEARCH_REPORT_DRAFT_CHECKED: frozenset(
        {RunStage.COMBINED_RESEARCH_REPORT_REVIEWED}
    ),
    RunStage.COMBINED_RESEARCH_REPORT_REVIEWED: frozenset(
        {RunStage.RESEARCHER_COMBINED_RESEARCH_REPORT_DECIDED}
    ),
    RunStage.RESEARCHER_COMBINED_RESEARCH_REPORT_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.CROSS_SOURCE_REPORT_VERIFIED: frozenset({RunStage.CROSS_SOURCE_INFERENCE_PROPOSED}),
    RunStage.CROSS_SOURCE_INFERENCE_PROPOSED: frozenset({RunStage.CROSS_SOURCE_INFERENCE_CHECKED}),
    RunStage.CROSS_SOURCE_INFERENCE_CHECKED: frozenset({RunStage.CROSS_SOURCE_INFERENCE_REVIEWED}),
    RunStage.CROSS_SOURCE_INFERENCE_REVIEWED: frozenset(
        {RunStage.RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED}
    ),
    RunStage.RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED: frozenset(
        {
            RunStage.APPROVED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.INFERENCE_HYPOTHESIS_LEDGER_SNAPSHOT_VERIFIED: frozenset(
        {RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED}
    ),
    RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED: frozenset(
        {RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_CHECKED}
    ),
    RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_CHECKED: frozenset(
        {RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEWED}
    ),
    RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEWED: frozenset(
        {RunStage.RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECIDED}
    ),
    RunStage.RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECIDED: frozenset(
        {RunStage.APPROVED, RunStage.BLOCKED}
    ),
    RunStage.INTEGRATED_REPORT_ASSEMBLY_SOURCES_VERIFIED: frozenset(
        {RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED}
    ),
    RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED: frozenset(
        {RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_CHECKED}
    ),
    RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_CHECKED: frozenset(
        {RunStage.INTEGRATED_RESEARCH_REPORT_REVIEWED}
    ),
    RunStage.INTEGRATED_RESEARCH_REPORT_REVIEWED: frozenset(
        {RunStage.RESEARCHER_INTEGRATED_RESEARCH_REPORT_DECIDED}
    ),
    RunStage.RESEARCHER_INTEGRATED_RESEARCH_REPORT_DECIDED: frozenset(
        {RunStage.APPROVED, RunStage.BLOCKED}
    ),
    RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED: frozenset({RunStage.DELIVERY_SCOPE_PROPOSED}),
    RunStage.DELIVERY_SCOPE_PROPOSED: frozenset(
        {RunStage.DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED}
    ),
    RunStage.DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED: frozenset(
        {RunStage.DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED}
    ),
    RunStage.DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED: frozenset(
        {RunStage.RESEARCHER_DELIVERY_SCOPE_DECIDED}
    ),
    RunStage.RESEARCHER_DELIVERY_SCOPE_DECIDED: frozenset({RunStage.APPROVED, RunStage.BLOCKED}),
    RunStage.REPORT_WRITING_INPUTS_VERIFIED: frozenset(
        {RunStage.FULL_RESEARCH_TASK_REPORT_PROPOSED}
    ),
    RunStage.FULL_RESEARCH_TASK_REPORT_PROPOSED: frozenset(
        {RunStage.FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED}
    ),
    RunStage.FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED: frozenset(
        {RunStage.FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED}
    ),
    RunStage.FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED: frozenset(
        {RunStage.RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED}
    ),
    RunStage.RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED: frozenset(
        {RunStage.APPROVED, RunStage.BLOCKED}
    ),
    RunStage.RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED: frozenset(
        {RunStage.RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED}
    ),
    RunStage.RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED: frozenset(
        {
            RunStage.RESEARCH_TASK_COMPLETED,
            RunStage.RESEARCH_TASK_PARTIAL,
            RunStage.RESEARCH_TASK_FAILED,
            RunStage.RESEARCH_TASK_CANCELLED,
        }
    ),
    RunStage.RESEARCH_TASK_COMPLETED: frozenset(),
    RunStage.RESEARCH_TASK_PARTIAL: frozenset(),
    RunStage.RESEARCH_TASK_FAILED: frozenset(),
    RunStage.RESEARCH_TASK_CANCELLED: frozenset(),
    RunStage.EXTERNAL_APPRAISAL_CONTEXT_PREPARED: frozenset(
        {RunStage.EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED}
    ),
    RunStage.EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED: frozenset(
        {RunStage.EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED}
    ),
    RunStage.EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED: frozenset(
        {RunStage.EXTERNAL_APPRAISAL_COMPARED}
    ),
    RunStage.EXTERNAL_APPRAISAL_COMPARED: frozenset(
        {
            RunStage.EXTERNAL_APPRAISAL_ADJUDICATED,
            RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED,
            RunStage.BLOCKED,
        }
    ),
    RunStage.EXTERNAL_APPRAISAL_ADJUDICATED: frozenset(
        {RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED}
    ),
    RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED: frozenset(
        {RunStage.EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED}
    ),
    RunStage.EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED: frozenset(
        {RunStage.EXTERNAL_APPRAISAL_RESEARCHER_DECIDED, RunStage.BLOCKED}
    ),
    RunStage.EXTERNAL_APPRAISAL_RESEARCHER_DECIDED: frozenset(
        {RunStage.EXTERNAL_APPRAISAL_IMPORTED, RunStage.BLOCKED}
    ),
    RunStage.EXTERNAL_APPRAISAL_IMPORTED: frozenset(),
    RunStage.APPROVED: frozenset(),
    RunStage.BLOCKED: frozenset(),
}


class RunEventError(RuntimeError):
    """Raised when an append-only workflow event violates identity or order."""


@dataclass(frozen=True, slots=True)
class RunEvent:
    schema_version: str
    event_id: str
    task_id: str
    workflow_id: str
    sequence: int
    stage: RunStage
    outcome: RunEventOutcome
    idempotency_key: str
    payload_sha256: str
    previous_event_id: str | None
    occurred_at_utc: str
    error_code: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RunEvent:
        required = {
            "schema_version",
            "event_id",
            "task_id",
            "workflow_id",
            "sequence",
            "stage",
            "outcome",
            "idempotency_key",
            "payload_sha256",
            "previous_event_id",
            "occurred_at_utc",
            "error_code",
        }
        if set(payload) != required:
            raise RunEventError("RunEvent fields do not match schema")
        try:
            event = cls(
                schema_version=str(payload["schema_version"]),
                event_id=str(payload["event_id"]),
                task_id=str(payload["task_id"]),
                workflow_id=str(payload["workflow_id"]),
                sequence=int(payload["sequence"]),
                stage=RunStage(str(payload["stage"])),
                outcome=RunEventOutcome(str(payload["outcome"])),
                idempotency_key=str(payload["idempotency_key"]),
                payload_sha256=str(payload["payload_sha256"]),
                previous_event_id=(
                    str(payload["previous_event_id"])
                    if payload["previous_event_id"] is not None
                    else None
                ),
                occurred_at_utc=str(payload["occurred_at_utc"]),
                error_code=(
                    str(payload["error_code"]) if payload["error_code"] is not None else None
                ),
            )
        except (TypeError, ValueError) as error:
            raise RunEventError("Invalid RunEvent payload") from error
        _validate_event_fields(event)
        if _event_id(event) != event.event_id:
            raise RunEventError("RunEvent content hash does not match event_id")
        return event


@dataclass(frozen=True, slots=True)
class RunState:
    schema_version: str
    task_id: str
    workflow_id: str
    current_stage: RunStage | None
    status: RunStatus
    event_count: int
    last_event_id: str | None
    event_log_relative_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RunEventStore:
    """Append hash-chained events and derive one workflow's current state."""

    def __init__(
        self,
        root: Path,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def root(self) -> Path:
        return self._root

    def append(
        self,
        *,
        task_id: str,
        workflow_id: str,
        stage: RunStage,
        outcome: RunEventOutcome,
        idempotency_key: str,
        payload_sha256: str,
        error_code: str | None = None,
    ) -> tuple[RunEvent, RunState]:
        _validate_identity(task_id, workflow_id, idempotency_key, payload_sha256)
        if outcome is RunEventOutcome.PASS and error_code is not None:
            raise RunEventError("Passing events cannot contain error_code")
        if outcome is RunEventOutcome.FAIL and not error_code:
            raise RunEventError("Failed events require error_code")

        workflow_directory = self._workflow_directory(task_id, workflow_id)
        workflow_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = workflow_directory / "events.lock"
        lock_descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            with os.fdopen(lock_descriptor, "r+b", closefd=True) as lock_handle:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
                events = self._load_events(task_id, workflow_id)
                existing = next(
                    (event for event in events if event.idempotency_key == idempotency_key),
                    None,
                )
                if existing is not None:
                    if (
                        existing.stage is not stage
                        or existing.outcome is not outcome
                        or existing.payload_sha256 != payload_sha256
                        or existing.error_code != error_code
                    ):
                        raise RunEventError(
                            "Idempotency key was already used for different event content"
                        )
                    return existing, self._state(task_id, workflow_id, events)

                current_stage = _last_pass_stage(events)
                allowed = _NEXT_PASS_STAGES[current_stage]
                if stage not in allowed:
                    raise RunEventError(
                        f"Stage {stage.value} cannot follow "
                        f"{current_stage.value if current_stage else 'START'}"
                    )

                event = RunEvent(
                    schema_version="1.0.0",
                    event_id="",
                    task_id=task_id,
                    workflow_id=workflow_id,
                    sequence=len(events) + 1,
                    stage=stage,
                    outcome=outcome,
                    idempotency_key=idempotency_key,
                    payload_sha256=payload_sha256,
                    previous_event_id=(events[-1].event_id if events else None),
                    occurred_at_utc=_runtime_timestamp(self._now()),
                    error_code=error_code,
                )
                event = RunEvent(
                    **{
                        **event.to_dict(),
                        "event_id": _event_id(event),
                    }
                )
                _append_private_json_line(
                    self._event_log_path(task_id, workflow_id), event.to_dict()
                )
                events.append(event)
                return event, self._state(task_id, workflow_id, events)
        except Exception:
            try:
                os.close(lock_descriptor)
            except OSError:
                pass
            raise

    def state(self, *, task_id: str, workflow_id: str) -> RunState:
        _validate_identity(task_id, workflow_id, "read-state", "0" * 64)
        return self._state(
            task_id,
            workflow_id,
            self._load_events(task_id, workflow_id),
        )

    def events(self, *, task_id: str, workflow_id: str) -> tuple[RunEvent, ...]:
        _validate_identity(task_id, workflow_id, "read-events", "0" * 64)
        return tuple(self._load_events(task_id, workflow_id))

    def _load_events(self, task_id: str, workflow_id: str) -> list[RunEvent]:
        path = self._event_log_path(task_id, workflow_id)
        if not path.exists():
            return []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise RunEventError("Cannot read workflow event log") from error
        events: list[RunEvent] = []
        idempotency_keys: set[str] = set()
        current_stage: RunStage | None = None
        for index, line in enumerate(lines, start=1):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise RunEventError("Workflow event log contains invalid JSON") from error
            if not isinstance(payload, dict):
                raise RunEventError("Workflow event log lines must contain objects")
            event = RunEvent.from_dict(payload)
            if event.task_id != task_id or event.workflow_id != workflow_id:
                raise RunEventError("Workflow event identity does not match its path")
            if event.sequence != index:
                raise RunEventError("Workflow event sequence is not contiguous")
            expected_previous = events[-1].event_id if events else None
            if event.previous_event_id != expected_previous:
                raise RunEventError("Workflow event hash chain is broken")
            if event.idempotency_key in idempotency_keys:
                raise RunEventError("Workflow event log repeats an idempotency key")
            idempotency_keys.add(event.idempotency_key)
            if event.stage not in _NEXT_PASS_STAGES[current_stage]:
                raise RunEventError("Workflow event contains an invalid stage transition")
            if event.outcome is RunEventOutcome.PASS:
                current_stage = event.stage
            events.append(event)
        return events

    def _state(
        self,
        task_id: str,
        workflow_id: str,
        events: list[RunEvent],
    ) -> RunState:
        current_stage = _last_pass_stage(events)
        if current_stage is RunStage.APPROVED:
            status = RunStatus.APPROVED
        elif current_stage is RunStage.BLOCKED:
            status = RunStatus.BLOCKED
        elif current_stage is RunStage.RESEARCH_TASK_COMPLETED:
            status = RunStatus.COMPLETED
        elif current_stage is RunStage.RESEARCH_TASK_PARTIAL:
            status = RunStatus.PARTIAL
        elif current_stage is RunStage.RESEARCH_TASK_FAILED:
            status = RunStatus.FAILED
        elif current_stage is RunStage.RESEARCH_TASK_CANCELLED:
            status = RunStatus.CANCELLED
        elif current_stage is RunStage.EXTERNAL_APPRAISAL_IMPORTED:
            status = RunStatus.EXTERNAL_APPRAISAL_IMPORTED
        else:
            status = RunStatus.ACTIVE
        return RunState(
            schema_version="1.0.0",
            task_id=task_id,
            workflow_id=workflow_id,
            current_stage=current_stage,
            status=status,
            event_count=len(events),
            last_event_id=events[-1].event_id if events else None,
            event_log_relative_path=self._event_log_path(task_id, workflow_id)
            .relative_to(self._root)
            .as_posix(),
        )

    def _workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        resolved = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not resolved.is_relative_to(self._root):
            raise RunEventError("Workflow path escapes the configured run root")
        return resolved

    def _event_log_path(self, task_id: str, workflow_id: str) -> Path:
        return self._workflow_directory(task_id, workflow_id) / "events.jsonl"


def _last_pass_stage(events: list[RunEvent]) -> RunStage | None:
    return next(
        (event.stage for event in reversed(events) if event.outcome is RunEventOutcome.PASS),
        None,
    )


def _validate_identity(
    task_id: str,
    workflow_id: str,
    idempotency_key: str,
    payload_sha256: str,
) -> None:
    if not TASK_ID_PATTERN.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
        raise RunEventError("Invalid task_id")
    if (
        not WORKFLOW_ID_PATTERN.fullmatch(workflow_id)
        or workflow_id in {".", ".."}
        or ".." in workflow_id
    ):
        raise RunEventError("Invalid workflow_id")
    if not IDEMPOTENCY_KEY_PATTERN.fullmatch(idempotency_key):
        raise RunEventError("Invalid idempotency_key")
    if len(payload_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in payload_sha256
    ):
        raise RunEventError("payload_sha256 must be lowercase hexadecimal SHA-256")


def _runtime_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise RunEventError("Runtime clock must return an aware date-time")
    return value.astimezone(UTC).isoformat()


def _validate_event_fields(event: RunEvent) -> None:
    if event.schema_version != "1.0.0":
        raise RunEventError("Unsupported RunEvent schema")
    _validate_identity(
        event.task_id,
        event.workflow_id,
        event.idempotency_key,
        event.payload_sha256,
    )
    if event.sequence < 1:
        raise RunEventError("RunEvent sequence must be positive")
    if event.outcome is RunEventOutcome.PASS and event.error_code is not None:
        raise RunEventError("Passing RunEvent cannot contain error_code")
    if event.outcome is RunEventOutcome.FAIL and not event.error_code:
        raise RunEventError("Failed RunEvent requires error_code")
    try:
        datetime.fromisoformat(event.occurred_at_utc)
    except ValueError as error:
        raise RunEventError("RunEvent occurred_at_utc is invalid") from error


def _event_id(event: RunEvent) -> str:
    payload = event.to_dict()
    payload.pop("event_id", None)
    digest = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()[:16]
    return f"event_{digest}"


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _append_private_json_line(path: Path, payload: dict[str, Any]) -> None:
    content = _canonical_json_bytes(payload) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "ab") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
