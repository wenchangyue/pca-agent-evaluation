from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator


def test_capability_update_milestone_requires_human_gate() -> None:
    root = Path(__file__).resolve().parents[2]
    schema = json.loads(
        (root / "schemas/capability_update_milestone.schema.json").read_text()
    )
    artifact = {
        "relative_path": "task/candidate/artifact.json",
        "sha256": "a" * 64,
        "status": "PROMOTION_PENDING",
    }
    payload = {
        "schema_version": "1.0.0",
        "task_id": "candidate-test",
        "milestone_id": "M3b",
        "status": "HUMAN_DECISION_REQUIRED",
        "candidate": {
            "candidate_id": "candidate_0123456789abcdef",
            "attempt_id": "attempt_0123456789abcdef",
            "review_id": "review_0123456789abcdef",
            "target_capability_id": "pca.survival.example",
            "current_capability_version": "0.1.0",
            "proposed_capability_version": "0.2.0-candidate.1",
            "candidate_status": "PROMOTION_PENDING",
        },
        "source": {
            "package_name": "example",
            "package_version": "1.0.0",
            "distribution_filename": "example.whl",
            "distribution_sha256": "b" * 64,
            "declared_license": "MIT",
            "source_url": "https://example.org",
            "verifier_profile_id": "profile_v1",
            "verifier_profile_sha256": "c" * 64,
        },
        "artifacts": {
            "proposal": artifact,
            "evaluation": artifact,
            "review": artifact,
        },
        "verifier_outcomes": [
            {
                "verifier_id": "public",
                "visibility": "PUBLIC",
                "status": "PASS",
            }
        ],
        "gates": {
            "isolated_environment": True,
            "distribution_identity_passed": True,
            "public_verifier_passed": True,
            "hidden_verifier_passed": True,
            "regression_verifier_passed": True,
            "production_registry_unchanged": True,
            "read_only_review_complete": True,
            "human_decision_recorded": False,
            "registry_change_completed": False,
        },
        "recommendation": "CONSIDER_OPTIONAL_VERIFIER_ONLY",
        "unresolved_risks": ["Human review remains required."],
        "superseded_artifacts": [],
    }
    Draft202012Validator(schema).validate(payload)
