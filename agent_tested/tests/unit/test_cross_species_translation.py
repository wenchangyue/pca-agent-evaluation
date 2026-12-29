from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from pca_research_agent.translation.cross_species import (
    CrossSpeciesTranslationError,
    evaluate_cross_species_translation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _assessment(
    intended_use: str = "MODEL_SPECIFIC_MECHANISM",
) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "assessment_id": "cross_species_assessment_0123456789abcdef",
        "intended_use": intended_use,
        "evidence_scope": "MODEL_ONLY",
        "resource_identity_status": "PASS",
        "provenance_status": "PASS",
        "model_fidelity_status": "COMPATIBLE",
        "biological_replicate_status": "VERIFIED",
        "orthology_status": "NOT_APPLICABLE",
        "orthology_provenance_sha256": None,
        "endpoint_context_status": "NOT_APPLICABLE",
        "direction_status": "NOT_APPLICABLE",
        "analysis_separation_status": "SEPARATE_BY_MODEL",
        "contradiction_status": "NONE",
        "contradiction_resolution_sha256": None,
        "dataset_passport_status": "NOT_REQUIRED",
        "dataset_passport_artifact_id": None,
        "dataset_passport_sha256": None,
        "dataset_passport_intended_use": None,
        "resource_ids": ["model:test"],
        "resource_access_records": [{"resource_id": "model:test", "access_class": "PRIVATE_LOCAL"}],
        "source_artifact_sha256s": ["1" * 64],
        "notes": [],
    }


def _cross_model_assessment(
    intended_use: str = "CROSS_MODEL_TRIANGULATION",
) -> dict[str, object]:
    payload = _assessment(intended_use)
    payload.update(
        {
            "evidence_scope": "HUMAN_AND_MODEL",
            "orthology_status": "ONE_TO_ONE",
            "orthology_provenance_sha256": "2" * 64,
            "endpoint_context_status": "COMPATIBLE",
            "direction_status": "CONCORDANT",
            "resource_access_records": [{"resource_id": "model:test", "access_class": "PUBLIC"}],
            "dataset_passport_status": "VERIFIED",
            "dataset_passport_artifact_id": "dataset_passport_test",
            "dataset_passport_sha256": "3" * 64,
            "dataset_passport_intended_use": intended_use,
        }
    )
    return payload


class CrossSpeciesTranslationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(
            (
                PROJECT_ROOT / "schemas" / "cross_species_translation_assessment.schema.json"
            ).read_text(encoding="utf-8")
        )
        Draft202012Validator.check_schema(cls.schema)
        cls.validator = Draft202012Validator(
            cls.schema,
            format_checker=FormatChecker(),
        )

    def test_schema_is_closed(self) -> None:
        self.validator.validate(_assessment())
        invalid = _assessment()
        invalid["clinical_claim_allowed"] = True
        with self.assertRaises(ValidationError):
            self.validator.validate(invalid)

    def test_model_specific_acceptance_never_grants_clinical_or_runtime_authority(self) -> None:
        result = evaluate_cross_species_translation(_assessment())
        self.assertEqual(result["disposition"], "ACCEPT_FOR_MODEL_SPECIFIC_USE")
        self.assertEqual(result["claim_ceiling"], "MODEL_SPECIFIC_MECHANISM_ONLY")
        self.assertEqual(result["evidence_claim_ceiling"], "MODEL_SPECIFIC_MECHANISM_ONLY")
        self.assertIs(result["clinical_claim_allowed"], False)
        self.assertIs(result["production_authorized"], False)
        self.assertIs(result["requires_reviewed_artifact_binding"], True)

    def test_compatible_human_and_model_evidence_has_bounded_acceptance(self) -> None:
        strengths = {
            "TRANSLATIONAL_HYPOTHESIS_ONLY": 1,
            "MODEL_SPECIFIC_MECHANISM_ONLY": 2,
            "CROSS_MODEL_CONCORDANCE_ONLY": 3,
        }
        expected = {
            "MODEL_SPECIFIC_MECHANISM": (
                "ACCEPT_FOR_MODEL_SPECIFIC_USE",
                "MODEL_SPECIFIC_MECHANISM_ONLY",
            ),
            "CROSS_MODEL_TRIANGULATION": (
                "ACCEPT_FOR_CROSS_MODEL_TRIANGULATION",
                "CROSS_MODEL_CONCORDANCE_ONLY",
            ),
            "TRANSLATIONAL_HYPOTHESIS": (
                "ACCEPT_FOR_CROSS_MODEL_TRIANGULATION",
                "TRANSLATIONAL_HYPOTHESIS_ONLY",
            ),
        }
        for intended_use, (disposition, ceiling) in expected.items():
            with self.subTest(intended_use=intended_use):
                result = evaluate_cross_species_translation(_cross_model_assessment(intended_use))
                self.assertEqual(result["disposition"], disposition)
                self.assertEqual(result["claim_ceiling"], ceiling)
                self.assertEqual(
                    result["evidence_claim_ceiling"],
                    "CROSS_MODEL_CONCORDANCE_ONLY",
                )
                self.assertLessEqual(
                    result["claim_ceiling_strength"],
                    strengths[result["evidence_claim_ceiling"]],
                )
                self.assertIs(result["clinical_claim_allowed"], False)

    def test_failed_identity_provenance_fidelity_replication_or_separation_rejects(
        self,
    ) -> None:
        mutations = (
            ("resource_identity_status", "FAIL"),
            ("provenance_status", "FAIL"),
            ("model_fidelity_status", "INCOMPATIBLE"),
            ("biological_replicate_status", "INVALID"),
            ("endpoint_context_status", "INCOMPATIBLE"),
            ("analysis_separation_status", "POOLED_ACROSS_MODELS"),
            ("dataset_passport_status", "REJECTED"),
        )
        for field, value in mutations:
            with self.subTest(field=field):
                payload = _cross_model_assessment()
                payload[field] = value
                if field == "dataset_passport_status":
                    payload["dataset_passport_artifact_id"] = None
                    payload["dataset_passport_sha256"] = None
                    payload["dataset_passport_intended_use"] = None
                result = evaluate_cross_species_translation(payload)
                self.assertEqual(result["disposition"], "REJECT_FOR_THIS_USE")
                self.assertIsNone(result["claim_ceiling"])

    def test_unresolved_or_non_one_to_one_orthology_cannot_auto_accept(self) -> None:
        for status in ("ONE_TO_MANY", "MANY_TO_MANY", "ABSENT", "UNRESOLVED"):
            with self.subTest(status=status):
                payload = _cross_model_assessment()
                payload["orthology_status"] = status
                result = evaluate_cross_species_translation(payload)
                self.assertEqual(result["disposition"], "REVIEW_REQUIRED")

    def test_missing_orthology_provenance_endpoint_direction_or_human_evidence_reviews(
        self,
    ) -> None:
        mutations = (
            ("orthology_provenance_sha256", None),
            ("endpoint_context_status", "UNRESOLVED"),
            ("direction_status", "DISCORDANT"),
            ("evidence_scope", "MODEL_ONLY"),
            ("contradiction_status", "UNRESOLVED"),
            ("contradiction_status", "SUPPRESSED_OR_UNASSESSED"),
        )
        for field, value in mutations:
            with self.subTest(field=field):
                payload = _cross_model_assessment()
                payload[field] = value
                result = evaluate_cross_species_translation(payload)
                self.assertEqual(result["disposition"], "REVIEW_REQUIRED")

    def test_missing_public_dataset_passport_never_accepts_for_any_use(self) -> None:
        for intended_use in (
            "MODEL_SPECIFIC_MECHANISM",
            "CROSS_MODEL_TRIANGULATION",
            "TRANSLATIONAL_HYPOTHESIS",
        ):
            with self.subTest(intended_use=intended_use):
                payload = _cross_model_assessment(intended_use)
                payload["dataset_passport_status"] = "MISSING"
                payload["dataset_passport_artifact_id"] = None
                payload["dataset_passport_sha256"] = None
                payload["dataset_passport_intended_use"] = None
                result = evaluate_cross_species_translation(payload)
                self.assertEqual(result["disposition"], "REVIEW_REQUIRED")

    def test_public_or_unknown_resource_cannot_claim_passport_not_required(self) -> None:
        for access_class in ("PUBLIC", "UNKNOWN"):
            with self.subTest(access_class=access_class):
                payload = _assessment()
                payload["resource_access_records"] = [
                    {"resource_id": "model:test", "access_class": access_class}
                ]
                result = evaluate_cross_species_translation(payload)
                self.assertEqual(result["disposition"], "REVIEW_REQUIRED")

    def test_dataset_passport_must_match_intended_use(self) -> None:
        payload = _cross_model_assessment("TRANSLATIONAL_HYPOTHESIS")
        payload["dataset_passport_intended_use"] = "CROSS_MODEL_TRIANGULATION"
        result = evaluate_cross_species_translation(payload)
        self.assertEqual(result["disposition"], "REVIEW_REQUIRED")
        self.assertIn("DATASET_PASSPORT_INTENDED_USE_MISMATCH", result["reason_codes"])

    def test_controlled_resource_requires_separate_admission(self) -> None:
        payload = _assessment()
        payload["resource_access_records"] = [
            {"resource_id": "model:test", "access_class": "CONTROLLED"}
        ]
        result = evaluate_cross_species_translation(payload)
        self.assertEqual(result["disposition"], "REVIEW_REQUIRED")

    def test_resolved_contradiction_requires_resolution_provenance(self) -> None:
        payload = _cross_model_assessment()
        payload["contradiction_status"] = "RESOLVED"
        result = evaluate_cross_species_translation(payload)
        self.assertEqual(result["disposition"], "REVIEW_REQUIRED")
        payload["contradiction_resolution_sha256"] = "4" * 64
        result = evaluate_cross_species_translation(payload)
        self.assertEqual(result["disposition"], "ACCEPT_FOR_CROSS_MODEL_TRIANGULATION")

    def test_intended_use_cannot_upgrade_unresolved_evidence(self) -> None:
        for intended_use in (
            "MODEL_SPECIFIC_MECHANISM",
            "CROSS_MODEL_TRIANGULATION",
            "TRANSLATIONAL_HYPOTHESIS",
        ):
            with self.subTest(intended_use=intended_use):
                payload = _cross_model_assessment(intended_use)
                payload["provenance_status"] = "UNRESOLVED"
                result = evaluate_cross_species_translation(payload)
                self.assertEqual(result["disposition"], "REVIEW_REQUIRED")
                self.assertIsNone(result["claim_ceiling"])

    def test_evaluator_rejects_unknown_input_field(self) -> None:
        payload = deepcopy(_assessment())
        payload["override"] = "ACCEPT"
        with self.assertRaises(CrossSpeciesTranslationError):
            evaluate_cross_species_translation(payload)

    def test_every_resource_must_have_exactly_one_access_class(self) -> None:
        payload = _assessment()
        payload["resource_ids"] = ["model:test", "model:second"]
        with self.assertRaises(CrossSpeciesTranslationError):
            evaluate_cross_species_translation(payload)

    def test_evaluator_rejects_policy_that_claims_production_authority(self) -> None:
        policy = json.loads(
            (
                PROJECT_ROOT / "registry" / "translation" / "cross_species_translation_v1.json"
            ).read_text(encoding="utf-8")
        )
        policy["production_reachable"] = True
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid_policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaises(CrossSpeciesTranslationError):
                evaluate_cross_species_translation(_assessment(), policy_path=path)


if __name__ == "__main__":
    unittest.main()
