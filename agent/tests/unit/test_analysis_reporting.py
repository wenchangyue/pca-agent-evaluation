from __future__ import annotations

import unittest

from pca_research_agent.analysis.reporting import _render_spop_erg_report


class AnalysisReportingTests(unittest.TestCase):
    def test_report_uses_manifest_numbers_and_preserves_claim_boundary(self) -> None:
        stage = {
            "task_id": "task",
            "analysis_id": "analysis_0123456789abcdef",
            "workflow_id": "pca.genomics.spop_erg_mutual_exclusivity",
            "workflow_version": "0.1.0",
            "research_question": "Are the two molecular events mutually exclusive?",
            "dataset_snapshot": {
                "study_id": "prad_tcga_pan_can_atlas_2018",
                "study_name": "Prostate Adenocarcinoma",
                "retrieved_at_utc": "2026-07-28T00:00:00+00:00",
                "import_date": "2026-07-01",
                "reference_genome": "hg19",
            },
            "runtime_environment": {
                "python_version": "3.12.13",
                "package_version": "0.1.0.dev0",
            },
            "commands": [
                {
                    "command_id": "r_statistical_analysis",
                    "executable_version": "Rscript (R) version 4.5.3",
                }
            ],
            "statistical_summary": {
                "n_total": 494,
                "n_spop_mutant": 55,
                "n_spop_wild_type": 439,
                "n_erg_sv_positive": 203,
                "n_both": 1,
                "n_erg_only": 202,
                "erg_sv_prevalence_in_spop_mutant": 1 / 55,
                "erg_sv_prevalence_in_spop_wild_type": 202 / 439,
                "odds_ratio": 0.021814,
                "odds_ratio_ci_low": 0.000542,
                "odds_ratio_ci_high": 0.129294,
                "p_value": 1.93e-12,
            },
            "validation_results": [
                {
                    "validation_id": "cohort_identity",
                    "severity": "PASS",
                    "observed": "n=494",
                }
            ],
        }
        final = {
            "approved_interpretation": "The events were negatively associated.",
            "claim_boundary": "The association does not establish causality.",
            "limitations": ["Single cohort."],
        }
        review = {"warnings": ["Same model-family review."]}
        report = _render_spop_erg_report(stage, final, review)
        self.assertIn("1 of 55 SPOP-mutant tumors (1.8%)", report)
        self.assertIn("OR = 0.022", report)
        self.assertIn("near-mutual exclusivity", report)
        self.assertIn("does not establish causality", report)
        self.assertNotIn("SPOP causes", report)
        self.assertNotIn("SPOP drives", report)


if __name__ == "__main__":
    unittest.main()
