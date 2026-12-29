from __future__ import annotations

import json
import unittest
from pathlib import Path

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class CapabilityPromotionSchemaTests(unittest.TestCase):
    def test_complete_promotion_matches_schema(self) -> None:
        artifact = {
            "scope": "PROJECT",
            "relative_path": "registry/example.json",
            "sha256": "a" * 64,
            "byte_size": 1,
        }
        payload = {
            "schema_version": "1.0.0",
            "task_id": "promotion-test",
            "candidate_id": "candidate_bcd51363ddc17d61",
            "attempt_id": "attempt_31a4d6f40422caf0",
            "review_id": "review_4c86685039f7ae02",
            "status": "COMPLETE",
            "completed_at_utc": "2026-07-28T19:12:56+00:00",
            "decision": {
                **artifact,
                "scope": "RUNS",
                "relative_path": "promotion_decision.json",
            },
            "approved_scope": {
                "capability_id": "pca.survival.cox_lifelines_verifier",
                "capability_version": "0.1.0",
                "maturity": "EXPERIMENTAL",
                "distribution_mode": "ON_DEMAND",
                "primary_implementation": "R survival",
            },
            "production_artifacts": {
                "primary_descriptor": artifact,
                "optional_descriptor": artifact,
                "workflow": artifact,
                "tool": artifact,
                "runtime_adapter": artifact,
                "manifest_schema": artifact,
            },
            "real_verification": {
                **artifact,
                "scope": "RUNS",
                "relative_path": "optional_verifier_manifest.json",
            },
            "checks": {
                "human_approval_matches_evaluation_and_review": True,
                "primary_r_descriptor_unchanged": True,
                "optional_descriptor_is_experimental": True,
                "distribution_is_on_demand": True,
                "lifelines_absent_from_default_dependencies": True,
                "real_optional_verification_passed": True,
                "optional_verifier_cannot_change_primary_result": True,
                "optional_verifier_cannot_enter_claim_ledger": True,
            },
            "registry_change_completed": True,
        }
        schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "capability_promotion_manifest.schema.json"
            ).read_text(encoding="utf-8")
        )
        jsonschema.validate(payload, schema)


if __name__ == "__main__":
    unittest.main()
