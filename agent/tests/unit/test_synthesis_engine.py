from __future__ import annotations

import shutil
import subprocess
import unittest

from pca_research_agent.evidence.synthesis_engine import (
    MetaforSynthesisRunner,
    SynthesisEngineError,
    prepare_meta_inputs,
    verify_meta_execution,
)


def _hr_records() -> list[dict[str, object]]:
    return [
        {
            "pmid": "1001",
            "effect_measure": "HR",
            "estimate": 1.5,
            "lower_ci": 1.1,
            "upper_ci": 2.05,
            "ci_level": 0.95,
        },
        {
            "pmid": "1002",
            "effect_measure": "HR",
            "estimate": 1.2,
            "lower_ci": 0.9,
            "upper_ci": 1.6,
            "ci_level": 0.95,
        },
    ]


class SynthesisEngineTests(unittest.TestCase):
    def test_ratio_inputs_are_log_transformed_and_duplicate_pmids_fail(
        self,
    ) -> None:
        effects = prepare_meta_inputs(_hr_records(), effect_measure="HR")
        self.assertEqual(
            [item["transformation"] for item in effects],
            ["LOG", "LOG"],
        )
        self.assertTrue(all(item["standard_error"] > 0 for item in effects))
        self.assertTrue(
            all(
                item["standard_error_method"]
                == "AVERAGED_FROM_TWO_SIDED_CI"
                for item in effects
            )
        )
        self.assertTrue(
            all(item["ci_asymmetry_ratio"] >= 1 for item in effects)
        )

        duplicate = _hr_records()
        duplicate[1]["pmid"] = duplicate[0]["pmid"]
        with self.assertRaisesRegex(
            SynthesisEngineError,
            "independent effect",
        ):
            prepare_meta_inputs(duplicate, effect_measure="HR")

    def test_correlation_boundaries_and_measure_mismatch_fail(self) -> None:
        records = _hr_records()
        records[0].update(
            {
                "effect_measure": "CORRELATION",
                "estimate": 0.5,
                "lower_ci": -1.0,
                "upper_ci": 0.8,
            }
        )
        records[1].update(
            {
                "effect_measure": "CORRELATION",
                "estimate": 0.2,
                "lower_ci": -0.1,
                "upper_ci": 0.4,
            }
        )
        with self.assertRaisesRegex(
            SynthesisEngineError,
            "inside",
        ):
            prepare_meta_inputs(records, effect_measure="CORRELATION")

        with self.assertRaisesRegex(
            SynthesisEngineError,
            "one measure",
        ):
            prepare_meta_inputs(_hr_records(), effect_measure="RR")

    def test_real_metafor_paired_models_when_available(self) -> None:
        rscript = shutil.which("Rscript")
        if rscript is None:
            self.skipTest("Rscript is not installed")
        available = subprocess.run(
            [
                rscript,
                "-e",
                (
                    "quit(status=ifelse("
                    "requireNamespace('metafor', quietly=TRUE),0,1))"
                ),
            ],
            check=False,
            capture_output=True,
            timeout=20,
        )
        if available.returncode != 0:
            self.skipTest("R metafor is not installed")
        result = MetaforSynthesisRunner(rscript=rscript).run(
            _hr_records(),
            effect_measure="HR",
        )
        meta = result["meta_analysis"]
        self.assertEqual(
            [
                meta["common_effect"]["model"],
                meta["random_effects"]["model"],
            ],
            [
                "COMMON_EFFECT_INVERSE_VARIANCE",
                "RANDOM_EFFECTS_REML_KNHA",
            ],
        )
        self.assertFalse(meta["primary_model_selected"])
        self.assertIsNone(meta["prediction_interval"])
        self.assertEqual(meta["leave_one_out"], [])
        self.assertTrue(
            result["qc"]["independent_common_effect_recalculated"]
        )
        self.assertFalse(
            result["qc"]["small_study_effect_test_performed"]
        )
        verify_meta_execution(
            _hr_records(),
            effect_measure="HR",
            input_effects=result["input_effects"],
            meta_analysis=meta,
        )
        tampered = dict(meta)
        tampered["common_effect"] = dict(meta["common_effect"])
        tampered["common_effect"]["estimate"] = 9.0
        with self.assertRaisesRegex(
            SynthesisEngineError,
            "recalculation",
        ):
            verify_meta_execution(
                _hr_records(),
                effect_measure="HR",
                input_effects=result["input_effects"],
                meta_analysis=tampered,
            )
        bad_df = dict(meta)
        bad_df["heterogeneity"] = dict(meta["heterogeneity"])
        bad_df["heterogeneity"]["df"] = 2
        with self.assertRaisesRegex(
            SynthesisEngineError,
            "degrees of freedom",
        ):
            verify_meta_execution(
                _hr_records(),
                effect_measure="HR",
                input_effects=result["input_effects"],
                meta_analysis=bad_df,
            )


if __name__ == "__main__":
    unittest.main()
