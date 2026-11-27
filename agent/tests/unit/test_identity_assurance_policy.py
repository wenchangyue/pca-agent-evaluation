from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.security.identity_assurance import (
    IdentityAssurancePolicyCatalog,
    IdentityAssurancePolicyCatalogError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class IdentityAssurancePolicyCatalogTests(unittest.TestCase):
    def test_catalog_is_default_deny_and_reference_only(self) -> None:
        result = IdentityAssurancePolicyCatalog().load()
        self.assertEqual(
            result["status"],
            "IDENTITY_ASSURANCE_POLICY_SELECTION_REQUIRED",
        )
        self.assertIsNone(result["active_policy"])
        self.assertEqual(set(result["authority"].values()), {False})
        catalog = result["catalog"]
        self.assertEqual(catalog["default_policy"]["status"], "NOT_CONFIGURED")
        self.assertFalse(
            catalog["default_policy"]["accepts_self_declared_unverified"]
        )
        self.assertFalse(catalog["default_policy"]["can_authorize_materialization"])
        self.assertEqual(len(catalog["profiles"]), 4)
        self.assertEqual(
            {item["deployment_mode"] for item in catalog["profiles"]},
            {
                "LOCAL_SINGLE_USER",
                "SHARED_WORKSTATION",
                "INSTITUTIONAL_FEDERATED",
                "REMOTE_MULTI_USER",
            },
        )
        self.assertEqual(
            {item["accepts_self_declared_unverified"] for item in catalog["profiles"]},
            {False},
        )

    def test_catalog_identity_and_source_hash_are_deterministic(self) -> None:
        first = IdentityAssurancePolicyCatalog().load()
        second = IdentityAssurancePolicyCatalog().load()
        self.assertEqual(first, second)
        self.assertEqual(len(first["catalog_identity_sha256"]), 64)
        self.assertEqual(len(first["catalog_artifact"]["sha256"]), 64)
        self.assertEqual(
            first["catalog_artifact"]["relative_path"],
            "registry/security/identity_assurance_policy_profiles.json",
        )

    def test_schema_valid_but_semantically_incomplete_modes_fail_closed(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog_path = root / "catalog.json"
            schema_path = root / "schema.json"
            shutil.copy2(
                PROJECT_ROOT
                / "schemas"
                / "deployment_identity_assurance_policy_catalog.schema.json",
                schema_path,
            )
            payload = json.loads(
                (
                    PROJECT_ROOT
                    / "registry"
                    / "security"
                    / "identity_assurance_policy_profiles.json"
                ).read_text(encoding="utf-8")
            )
            payload["profiles"][1]["deployment_mode"] = "LOCAL_SINGLE_USER"
            catalog_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAssurancePolicyCatalogError,
                "default-deny semantics",
            ):
                IdentityAssurancePolicyCatalog(
                    project_root=root,
                    catalog_path=catalog_path,
                    schema_path=schema_path,
                ).load()

    def test_any_self_declared_escalation_fails_schema(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog_path = root / "catalog.json"
            schema_path = root / "schema.json"
            shutil.copy2(
                PROJECT_ROOT
                / "schemas"
                / "deployment_identity_assurance_policy_catalog.schema.json",
                schema_path,
            )
            payload = json.loads(
                (
                    PROJECT_ROOT
                    / "registry"
                    / "security"
                    / "identity_assurance_policy_profiles.json"
                ).read_text(encoding="utf-8")
            )
            payload["profiles"][0]["accepts_self_declared_unverified"] = True
            catalog_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAssurancePolicyCatalogError,
                "violates Schema",
            ):
                IdentityAssurancePolicyCatalog(
                    project_root=root,
                    catalog_path=catalog_path,
                    schema_path=schema_path,
                ).load()

    def test_runtime_default_deny_rejects_permissive_future_schema(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog_path = root / "catalog.json"
            schema_path = root / "schema.json"
            catalog = json.loads(
                (
                    PROJECT_ROOT
                    / "registry"
                    / "security"
                    / "identity_assurance_policy_profiles.json"
                ).read_text(encoding="utf-8")
            )
            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "deployment_identity_assurance_policy_catalog.schema.json"
                ).read_text(encoding="utf-8")
            )
            default_properties = schema["properties"]["default_policy"]["properties"]
            default_properties["can_authorize_materialization"] = {"type": "boolean"}
            profile_properties = schema["$defs"]["profile"]["properties"]
            profile_properties["recommendation_status"] = {
                "enum": ["REFERENCE_ONLY_NOT_ACTIVE", "ACTIVE"]
            }
            schema_path.write_text(json.dumps(schema), encoding="utf-8")

            cases = (
                ("default", "default-deny semantics"),
                ("profile", "escalates unverified authority"),
            )
            for case, message in cases:
                with self.subTest(case=case):
                    altered = json.loads(json.dumps(catalog))
                    if case == "default":
                        altered["default_policy"]["can_authorize_materialization"] = True
                    else:
                        altered["profiles"][0]["recommendation_status"] = "ACTIVE"
                    catalog_path.write_text(json.dumps(altered), encoding="utf-8")
                    with self.assertRaisesRegex(
                        IdentityAssurancePolicyCatalogError,
                        message,
                    ):
                        IdentityAssurancePolicyCatalog(
                            project_root=root,
                            catalog_path=catalog_path,
                            schema_path=schema_path,
                        ).load()

    def test_missing_load_bearing_invariant_fails_runtime_semantics(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            catalog_path = root / "catalog.json"
            schema_path = root / "schema.json"
            shutil.copy2(
                PROJECT_ROOT
                / "schemas"
                / "deployment_identity_assurance_policy_catalog.schema.json",
                schema_path,
            )
            payload = json.loads(
                (
                    PROJECT_ROOT
                    / "registry"
                    / "security"
                    / "identity_assurance_policy_profiles.json"
                ).read_text(encoding="utf-8")
            )
            payload["global_invariants"].remove(
                "CALLER_OR_LLM_CANNOT_SUBMIT_AN_ASSURANCE_LEVEL_OR_PASS_RESULT"
            )
            payload["global_invariants"].append("NON_LOAD_BEARING_REPLACEMENT")
            catalog_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAssurancePolicyCatalogError,
                "default-deny semantics",
            ):
                IdentityAssurancePolicyCatalog(
                    project_root=root,
                    catalog_path=catalog_path,
                    schema_path=schema_path,
                ).load()

    def test_host_surface_exposes_no_activation_authority(self) -> None:
        result = CodexHostBridge.get_deployment_identity_assurance_policy_catalog()
        self.assertEqual(
            result["status"],
            "IDENTITY_ASSURANCE_POLICY_SELECTION_REQUIRED",
        )
        self.assertFalse(result["authority"]["can_activate_policy"])
        self.assertFalse(
            result["authority"]["can_create_materialization_authorization"]
        )


if __name__ == "__main__":
    unittest.main()
