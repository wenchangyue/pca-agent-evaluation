from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import jsonschema

from pca_research_agent.evidence.evidence_appraisal_models import (
    AppraisalRouteProfile,
)
from pca_research_agent.evidence.method_registry import (
    MethodRegistry,
    MethodRegistryError,
    MethodResolutionStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS_ROOT = PROJECT_ROOT / "registry" / "methods"


class MethodRegistryTests(unittest.TestCase):
    def test_default_registry_resolves_every_route(self) -> None:
        registry = MethodRegistry()
        self.assertEqual(registry.registry_version, "0.2.0")
        self.assertEqual(len(registry.descriptors()), 7)
        self.assertEqual(len(registry.snapshot_sha256), 64)
        self.assertTrue(
            all(
                item["canonical_payload_sha256"]
                for item in registry.snapshot_payload()["files"]
            )
        )

        active = {
            AppraisalRouteProfile.SYSTEMATIC_REVIEW_APPRAISAL,
            AppraisalRouteProfile.RANDOMIZED_INTERVENTION_APPRAISAL,
            AppraisalRouteProfile.NONRANDOMIZED_INTERVENTION_APPRAISAL,
            AppraisalRouteProfile.DIAGNOSTIC_ACCURACY_APPRAISAL,
            AppraisalRouteProfile.PREDICTION_MODEL_APPRAISAL,
            AppraisalRouteProfile.OBSERVATIONAL_EXPOSURE_APPRAISAL,
            AppraisalRouteProfile.PROGNOSTIC_FACTOR_APPRAISAL,
        }
        manual = {
            AppraisalRouteProfile.MECHANISTIC_APPRAISAL,
            AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL,
        }
        for route in AppraisalRouteProfile:
            with self.subTest(route=route):
                resolution = registry.resolve(route)
                if route in active:
                    self.assertEqual(
                        resolution.status,
                        MethodResolutionStatus.ACTIVE_METHOD_RESOLVED,
                    )
                    self.assertIsNotNone(resolution.descriptor)
                    self.assertEqual(
                        resolution.descriptor.route_profile,
                        route,
                    )
                elif route in manual:
                    self.assertEqual(
                        resolution.status,
                        MethodResolutionStatus.MANUAL_METHOD_SELECTION_REQUIRED,
                    )
                    self.assertIsNone(resolution.descriptor)
                else:
                    self.assertEqual(
                        resolution.status,
                        MethodResolutionStatus.NO_METHOD_APPLICABLE,
                    )
                    self.assertIsNone(resolution.descriptor)

    def test_descriptors_are_metadata_only_and_exclude_drafts(self) -> None:
        descriptors = MethodRegistry().descriptors()
        for descriptor in descriptors:
            with self.subTest(method=descriptor.method_id):
                self.assertTrue(descriptor.requires_full_text)
                self.assertFalse(descriptor.tool_content_bundled)
                self.assertFalse(
                    descriptor.automated_final_judgement_allowed
                )
                self.assertTrue(
                    descriptor.official_source_url.startswith("https://")
                )
        robins_i = next(
            item
            for item in descriptors
            if item.method_id == "pca.method.robins_i_2016"
        )
        self.assertIn(
            "ROBINS-I V2 November 2025 draft",
            robins_i.excluded_versions,
        )
        prediction = next(
            item
            for item in descriptors
            if item.method_id == "pca.method.probast_ai_2025"
        )
        self.assertIn("PROBAST-2019", prediction.excluded_versions)
        quips = next(
            item
            for item in descriptors
            if item.method_id == "pca.method.quips_2013"
        )
        self.assertEqual(
            quips.citation_doi,
            "10.7326/0003-4819-158-4-201302190-00009",
        )
        self.assertFalse(quips.tool_content_bundled)

    def test_registry_files_match_json_schemas(self) -> None:
        descriptor_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "method_descriptor.schema.json"
            ).read_text()
        )
        route_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "method_route_catalog.schema.json"
            ).read_text()
        )
        jsonschema.Draft202012Validator.check_schema(descriptor_schema)
        jsonschema.Draft202012Validator.check_schema(route_schema)
        jsonschema.validate(
            json.loads((METHODS_ROOT / "routes.json").read_text()),
            route_schema,
        )
        for descriptor_path in METHODS_ROOT.glob("*.json"):
            if descriptor_path.name == "routes.json":
                continue
            jsonschema.validate(
                json.loads(descriptor_path.read_text()),
                descriptor_schema,
            )

    def test_unknown_active_method_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "methods"
            shutil.copytree(METHODS_ROOT, root)
            catalog_path = root / "routes.json"
            catalog = json.loads(catalog_path.read_text())
            catalog["bindings"][0]["method_id"] = "pca.method.unknown"
            catalog_path.write_text(json.dumps(catalog))
            with self.assertRaisesRegex(
                MethodRegistryError,
                "unknown method",
            ):
                MethodRegistry(root)

    def test_missing_or_duplicate_route_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "methods"
            shutil.copytree(METHODS_ROOT, root)
            catalog_path = root / "routes.json"
            catalog = json.loads(catalog_path.read_text())
            catalog["bindings"][-1] = dict(catalog["bindings"][0])
            catalog_path.write_text(json.dumps(catalog))
            with self.assertRaisesRegex(
                MethodRegistryError,
                "Duplicate route",
            ):
                MethodRegistry(root)

    def test_snapshot_hash_changes_with_registry_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "methods"
            shutil.copytree(METHODS_ROOT, root)
            original = MethodRegistry(root).snapshot_sha256
            descriptor_path = root / "robis_0_1_0.json"
            descriptor = json.loads(descriptor_path.read_text())
            descriptor["known_limitations"].append(
                "Snapshot mutation for hash regression."
            )
            descriptor_path.write_text(json.dumps(descriptor))
            updated = MethodRegistry(root).snapshot_sha256
            self.assertNotEqual(original, updated)


if __name__ == "__main__":
    unittest.main()
