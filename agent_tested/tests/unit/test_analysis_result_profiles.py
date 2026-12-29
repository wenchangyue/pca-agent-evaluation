from __future__ import annotations

import copy
import unittest
from typing import Any

from pca_research_agent.analysis.result_profiles import (
    AnalysisResultProfileError,
    AnalysisResultProfileRegistry,
)


class AnalysisResultProfileTests(unittest.TestCase):
    def test_tp53_profile_preserves_real_primary_and_secondary_roles(self) -> None:
        stage, final, workflow = _tp53_retained_fields()
        result = AnalysisResultProfileRegistry().normalize(
            stage=stage,
            final=final,
            workflow_contract=workflow,
        )
        self.assertEqual(result["cohort"]["n_total"], 494)
        self.assertEqual(result["cohort"]["total_events"], 93)
        self.assertAlmostEqual(result["primary_result"]["estimate"], 2.04137289212336)
        self.assertAlmostEqual(result["primary_result"]["p_value"], 0.00474243795922738)
        self.assertEqual(
            [item["result_role"] for item in result["secondary_results"]],
            ["SENSITIVITY", "DESCRIPTIVE"],
        )
        self.assertEqual(result["qc_summary"]["status"], "PASS_WITH_WARNINGS")

    def test_tp53_inconsistent_event_count_is_rejected(self) -> None:
        stage, final, workflow = _tp53_retained_fields()
        stage["statistical_summary"]["events_total"] = 92
        with self.assertRaisesRegex(
            AnalysisResultProfileError,
            "event counts",
        ):
            AnalysisResultProfileRegistry().normalize(
                stage=stage,
                final=final,
                workflow_contract=workflow,
            )

    def test_tp53_missing_source_data_type_is_rejected(self) -> None:
        stage, final, workflow = _tp53_retained_fields()
        stage["artifacts"] = [
            item
            for item in stage["artifacts"]
            if item["artifact_type"] != "figure_at_risk_source_data"
        ]
        with self.assertRaisesRegex(
            AnalysisResultProfileError,
            "figure_at_risk_source_data",
        ):
            AnalysisResultProfileRegistry().normalize(
                stage=stage,
                final=final,
                workflow_contract=workflow,
            )


def _tp53_retained_fields() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Selected verified fields from analysis_05261b17becc0915."""

    artifact_types = (
        "analysis_workflow_contract",
        "analysis_code_snapshot",
        "analysis_figure",
        "analysis_statistics",
        "adjusted_cox_coefficients",
        "cox_ph_diagnostics",
        "kaplan_meier_summary",
        "figure_source_data",
        "figure_at_risk_source_data",
    )
    stage = {
        "workflow_id": "pca.survival.tp53_pfs",
        "workflow_version": "0.1.0",
        "research_question": (
            "In TCGA-PRAD, is protein-altering TP53 mutation status associated "
            "with cBioPortal progression-free survival?"
        ),
        "primary_hypothesis": (
            "TP53-mutant and TP53-wild-type tumors have different progression hazards."
        ),
        "analysis_unit": "one patient represented by one sequenced primary tumor sample",
        "resource_id": "cbioportal.prad_tcga_pan_can_atlas_2018",
        "dataset_snapshot": {
            "study_id": "prad_tcga_pan_can_atlas_2018",
            "study_name": "Prostate Adenocarcinoma (TCGA, PanCancer Atlas)",
            "retrieved_at_utc": "2026-07-28T17:20:11.742292+00:00",
        },
        "statistical_summary": {
            "n_total": 494,
            "events_total": 93,
            "n_tp53_mutant": 57,
            "events_tp53_mutant": 20,
            "n_tp53_wild_type": 437,
            "events_tp53_wild_type": 73,
            "endpoint": "cBioPortal PFS_MONTHS / PFS_STATUS",
            "primary_model": (
                "Cox proportional hazards; TP53 mutation status only; Efron ties"
            ),
            "primary_hazard_ratio": 2.04137289212336,
            "primary_ci_low": 1.24401738008179,
            "primary_ci_high": 3.34979506831499,
            "primary_wald_p": 0.00474243795922738,
            "multiple_testing": (
                "None; one prespecified primary hypothesis; log-rank and adjusted "
                "model are descriptive/sensitivity analyses"
            ),
            "sensitivity_model": (
                "Cox model adjusted for diagnosis age, pathological T stage, and ERG"
            ),
            "adjusted_tp53_hazard_ratio": 1.76210260427905,
            "adjusted_tp53_ci_low": 1.06784690607152,
            "adjusted_tp53_ci_high": 2.90772541490047,
            "adjusted_tp53_wald_p": 0.0266339123286056,
            "adjusted_n": 487,
            "adjusted_events": 92,
            "log_rank_chisq": 8.31724249201958,
            "log_rank_p": 0.00392704910819585,
        },
        "validation_results": [
            {
                "validation_id": "endpoint_descriptor_boundary",
                "severity": "WARNING",
                "message": "Endpoint detail is limited to the source descriptor.",
                "observed": "cBioPortal PFS",
            }
        ],
        "runtime_environment": {
            "python_version": "3.12.13",
            "r_version": "R 4.5.3",
        },
        "commands": [
            {"command_id": "r_survival_analysis"},
            {"command_id": "r_survival_figure"},
        ],
        "artifacts": [
            {
                "artifact_type": artifact_type,
                "relative_path": f"fixture/{index}",
                "sha256": f"{index:064x}",
                "byte_size": 1,
                "media_type": "application/octet-stream",
            }
            for index, artifact_type in enumerate(artifact_types, start=1)
        ],
    }
    final = {
        "workflow_id": "pca.survival.tp53_pfs",
        "workflow_version": "0.1.0",
        "approved_interpretation": (
            "TP53-mutant tumors had a higher progression hazard in this cohort only."
        ),
        "limitations": [
            "Single observational TCGA-PRAD cohort with no external validation.",
            "cBioPortal PFS is not biochemical recurrence-free survival.",
        ],
        "claim_boundary": (
            "This cohort association does not establish causality or clinical utility."
        ),
    }
    workflow = {
        "workflow_id": "pca.survival.tp53_pfs",
        "version": "0.1.0",
        "prostate_cancer_context": {
            "disease": "Prostate adenocarcinoma",
            "disease_stage": "Primary localized disease represented in TCGA-PRAD",
            "specimen": "Primary solid tumor",
            "treatment_context": "Treatment is not modeled",
            "data_modality": ["Somatic mutation", "Patient-level clinical data"],
        },
        "endpoint_definition": {
            "name": "Progression-free survival",
            "time_field": "PFS_MONTHS",
            "status_field": "PFS_STATUS",
            "event_value": "1:PROGRESSION",
            "censor_value": "0:CENSORED",
            "important_boundary": (
                "PFS is not relabeled as biochemical recurrence-free survival"
            ),
        },
        "research_subjects": [{"symbol": "TP53", "type": "gene"}],
    }
    return copy.deepcopy(stage), copy.deepcopy(final), copy.deepcopy(workflow)


if __name__ == "__main__":
    unittest.main()
