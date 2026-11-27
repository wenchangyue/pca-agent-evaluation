from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import jsonschema

from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.updates.promotion_v1_1 import (
    _validate_verification_bundle,
)
from pca_research_agent.updates.service import ControlledUpdateError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _artifact(
    path: Path,
    root: Path,
    artifact_type: str,
    media_type: str,
) -> dict[str, object]:
    return {
        "artifact_type": artifact_type,
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "byte_size": path.stat().st_size,
        "media_type": media_type,
    }


def _verification_fixture(
    root: Path,
) -> tuple[
    Path,
    Path,
    dict[str, object],
    dict[str, object],
    Path,
]:
    bundle = (
        root
        / "task"
        / "analyses"
        / "analysis_0123456789abcdef"
        / "optional_verifiers"
        / "lifelines"
        / "verification_0123456789abcdef"
    )
    data = bundle / "results" / "result.json"
    manifest_path = bundle / "optional_verifier_manifest.json"
    data.parent.mkdir(parents=True)
    data.write_text('{"result":1}\n', encoding="utf-8")
    data_reference = _artifact(
        data,
        root,
        "optional_cox_verifier_output",
        "application/json",
    )
    manifest = {
        "task_id": "task",
        "analysis_id": "analysis_0123456789abcdef",
        "verification_id": "verification_0123456789abcdef",
        "artifacts": [data_reference],
    }
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True),
        encoding="utf-8",
    )
    manifest_reference = _artifact(
        manifest_path,
        root,
        "optional_cox_verifier_manifest",
        "application/json",
    )
    index = {
        "schema_version": "1.1.0",
        "task_id": "task",
        "analysis_id": "analysis_0123456789abcdef",
        "verification_id": "verification_0123456789abcdef",
        "files": [data_reference, manifest_reference],
    }
    return bundle, manifest_path, manifest, index, data


class CapabilityPromotionV1_1Tests(unittest.TestCase):
    def test_complete_verification_bundle_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, manifest_path, manifest, index, _ = _verification_fixture(root)
            _validate_verification_bundle(
                bundle=bundle,
                runs_root=root,
                manifest=manifest,
                manifest_path=manifest_path,
                index=index,
            )

    def test_tampered_indexed_artifact_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, manifest_path, manifest, index, data = _verification_fixture(root)
            data.write_text('{"result":2}\n', encoding="utf-8")
            with self.assertRaisesRegex(
                ControlledUpdateError,
                "identity changed",
            ):
                _validate_verification_bundle(
                    bundle=bundle,
                    runs_root=root,
                    manifest=manifest,
                    manifest_path=manifest_path,
                    index=index,
                )

    def test_manifest_index_disagreement_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bundle, manifest_path, manifest, index, _ = _verification_fixture(root)
            manifest["artifacts"] = []
            with self.assertRaisesRegex(
                ControlledUpdateError,
                "do not exactly match",
            ):
                _validate_verification_bundle(
                    bundle=bundle,
                    runs_root=root,
                    manifest=manifest,
                    manifest_path=manifest_path,
                    index=index,
                )

    def test_promotion_schema_requires_deep_checks(self) -> None:
        artifact = {
            "scope": "PROJECT",
            "relative_path": "registry/example.json",
            "sha256": "a" * 64,
            "byte_size": 1,
        }
        payload = {
            "schema_version": "1.1.0",
            "task_id": "m3-lifelines-crosscheck-20260728",
            "candidate_id": "candidate_bcd51363ddc17d61",
            "attempt_id": "attempt_31a4d6f40422caf0",
            "review_id": "review_4c86685039f7ae02",
            "status": "COMPLETE",
            "completed_at_utc": "2026-07-28T20:00:00+00:00",
            "decision": {**artifact, "scope": "RUNS"},
            "approved_scope": {
                "capability_id": "pca.survival.cox_lifelines_verifier",
                "capability_version": "0.1.1",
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
                "promotion_schema": artifact,
                "dependency_lock": artifact,
                "vendor_dependency": artifact,
            },
            "real_verification": {**artifact, "scope": "RUNS"},
            "real_verification_index": {**artifact, "scope": "RUNS"},
            "checks": {
                "human_approval_matches_candidate_evaluation_and_review": True,
                "primary_r_descriptor_unchanged": True,
                "optional_descriptor_is_experimental": True,
                "distribution_is_on_demand": True,
                "lifelines_absent_from_default_dependencies": True,
                "complete_dependency_lock_hash_verified": True,
                "vendor_dependency_hash_verified": True,
                "real_optional_verification_schema_valid": True,
                "real_optional_verification_bundle_fully_verified": True,
                "real_optional_verification_passed": True,
                "optional_verifier_cannot_change_primary_result": True,
                "optional_verifier_cannot_enter_claim_ledger": True,
            },
            "supersedes_capability_version": "0.1.0",
            "registry_change_completed": True,
        }
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "capability_promotion_manifest_v1_1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        jsonschema.validate(payload, schema)
        payload["checks"].pop("real_optional_verification_bundle_fully_verified")
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(payload, schema)


if __name__ == "__main__":
    unittest.main()
