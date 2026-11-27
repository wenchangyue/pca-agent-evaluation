from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator


def test_generic_milestone_schema_accepts_survival_analysis() -> None:
    root = Path(__file__).resolve().parents[2]
    schema = json.loads(
        (root / "schemas/research_task_milestone_manifest_v2.schema.json").read_text()
    )
    artifact = {
        "relative_path": "task/artifact.json",
        "sha256": "a" * 64,
        "status": "COMPLETE",
    }
    payload = {
        "schema_version": "2.0.0",
        "task_id": "tp53-survival-test",
        "milestone_id": "M3a",
        "status": "COMPLETE",
        "research_question": "Is TP53 status associated with PFS?",
        "completed_at_utc": "2026-07-28T17:21:55+00:00",
        "plan": {**artifact, "status": "READY"},
        "evidence_artifacts": [],
        "analyses": [
            {
                "analysis_id": "analysis_0123456789abcdef",
                "workflow_id": "pca.survival.tp53_pfs",
                "workflow_version": "0.1.0",
                "stage_manifest": artifact,
                "scientific_review": {**artifact, "status": "APPROVED"},
                "final_manifest": {**artifact, "status": "APPROVED"},
                "report_manifest": artifact,
            }
        ],
        "gates": {
            "plan_integrity_verified": True,
            "deterministic_analysis_qc_passed": True,
            "scientific_analysis_review_approved": True,
            "report_complete": True,
            "can_enter_claim_ledger": False,
        },
        "result_summary": {
            "analysis_unit": "one primary tumor per patient",
            "counts": [
                {"name": "patients", "value": 494},
                {"name": "events", "value": 93},
            ],
            "effect_estimates": [
                {
                    "name": "TP53 mutation and PFS",
                    "measure": "hazard ratio",
                    "estimate": 2.04,
                    "ci_low": 1.24,
                    "ci_high": 3.35,
                    "p_value": 0.0047,
                    "model": "univariable Cox proportional hazards",
                }
            ],
            "interpretation": "Cohort-specific association.",
            "claim_boundary": "No causal or clinical-utility claim.",
        },
        "limitations": ["One observational cohort."],
        "superseded_attempts": [],
    }

    Draft202012Validator(schema).validate(payload)
