from __future__ import annotations

import hashlib
import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.security.identity_adapter_registry import (
    IdentityAdapterRegistry,
    IdentityAdapterRegistryError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADAPTER_ID = "identity_adapter_macos_local_authentication"
LOCAL_PROFILE = "identity_profile_local_single_user_0_1_0"
SHARED_PROFILE = "identity_profile_shared_workstation_0_1_0"


class IdentityAdapterRegistryTests(unittest.TestCase):
    def _inspect(self, *, project_root: Path | None = None) -> dict[str, object]:
        return IdentityAdapterRegistry(project_root=project_root).inspect(
            adapter_id=ADAPTER_ID,
            selected_profile_id=LOCAL_PROFILE,
        )

    def _copy_project_contracts(self, root: Path) -> None:
        shutil.copytree(PROJECT_ROOT / "schemas", root / "schemas")
        shutil.copytree(
            PROJECT_ROOT / "registry" / "security",
            root / "registry" / "security",
        )

    @staticmethod
    def _record_path(root: Path) -> Path:
        return (
            root
            / "registry"
            / "security"
            / "identity_adapter_verification_records"
            / "macos_local_authentication_0_1_0.json"
        )

    @staticmethod
    def _registry_path(root: Path) -> Path:
        return root / "registry" / "security" / "identity_adapter_descriptors.json"

    def _write_record_and_repin(
        self,
        root: Path,
        payload: dict[str, object],
    ) -> None:
        record_path = self._record_path(root)
        record_path.write_text(json.dumps(payload), encoding="utf-8")
        registry_path = self._registry_path(root)
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        registry["adapters"][0]["verification_record"]["record_sha256"] = (
            hashlib.sha256(record_path.read_bytes()).hexdigest()
        )
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

    @staticmethod
    def _artifact(root: Path, relative_path: str, content: bytes) -> dict[str, str]:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {
            "relative_path": relative_path,
            "sha256": hashlib.sha256(content).hexdigest(),
        }

    @staticmethod
    def _descriptor_identity(descriptor: dict[str, object]) -> str:
        identity = json.loads(json.dumps(descriptor))
        identity["verification_record"].pop("record_sha256")
        content = json.dumps(
            identity,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(content).hexdigest()

    def test_current_macos_adapter_is_explicitly_pending_and_closed(self) -> None:
        result = self._inspect()
        self.assertEqual(
            result["status"],
            "BLOCKED_IDENTITY_ADAPTER_NOT_VERIFIED",
        )
        self.assertFalse(result["runtime_eligible"])
        self.assertEqual(
            result["next_stage"],
            "IMPLEMENT_AND_INDEPENDENTLY_VERIFY_ADAPTER",
        )
        self.assertEqual(set(result["authority"].values()), {False})
        self.assertFalse(result["caller_assertion_input_accepted"])
        self.assertEqual(result["persistence"]["status"], "NOT_PERSISTED")
        self.assertEqual(
            result["blockers"],
            [
                "NATIVE_HELPER_NOT_IMPLEMENTED",
                "RUNTIME_ARTIFACT_NOT_AVAILABLE",
                "CODE_SIGNATURE_REQUIREMENT_NOT_PINNED",
                "ASSERTION_VERIFIER_NOT_IMPLEMENTED",
                "INDEPENDENT_SECURITY_REVIEW_REQUIRED",
            ],
        )
        profile = result["selected_profile_binding"]
        self.assertEqual(profile["deployment_mode"], "LOCAL_SINGLE_USER")
        self.assertEqual(
            profile["minimum_project_assurance"],
            "LOCAL_OS_SESSION_ATTESTED",
        )

    def test_registry_and_record_identities_are_deterministic(self) -> None:
        first = self._inspect()
        second = self._inspect()
        self.assertEqual(first, second)
        self.assertEqual(len(first["adapter_descriptor_identity_sha256"]), 64)
        self.assertEqual(
            first["adapter_descriptor_identity_sha256"],
            first["verification_record"]["adapter_binding"][
                "descriptor_identity_sha256"
            ],
        )
        self.assertEqual(
            first["adapter_registry"]["artifact"]["relative_path"],
            "registry/security/identity_adapter_descriptors.json",
        )
        self.assertEqual(
            first["verification_record_artifact"]["relative_path"],
            "registry/security/identity_adapter_verification_records/"
            "macos_local_authentication_0_1_0.json",
        )
        self.assertEqual(
            first["adapter_descriptor"]["verification_record"]["record_sha256"],
            first["verification_record_artifact"]["sha256"],
        )
        for field in (
            "catalog_identity_sha256",
            "catalog_artifact_sha256",
            "profile_identity_sha256",
        ):
            self.assertEqual(len(first["selected_profile_binding"][field]), 64)

    def test_host_readiness_surface_remains_read_only(self) -> None:
        result = CodexHostBridge.inspect_identity_adapter_verification_readiness(
            ADAPTER_ID,
            LOCAL_PROFILE,
        )
        self.assertEqual(
            result["status"],
            "BLOCKED_IDENTITY_ADAPTER_NOT_VERIFIED",
        )
        self.assertFalse(result["caller_assertion_input_accepted"])
        self.assertEqual(set(result["authority"].values()), {False})

    def test_adapter_cannot_be_substituted_for_shared_profile(self) -> None:
        with self.assertRaisesRegex(
            IdentityAdapterRegistryError,
            "does not satisfy the selected profile binding",
        ):
            IdentityAdapterRegistry().inspect(
                adapter_id=ADAPTER_ID,
                selected_profile_id=SHARED_PROFILE,
            )

    def test_unknown_and_path_like_identifiers_fail_closed(self) -> None:
        for adapter_id in ("identity_adapter_unknown", "identity_adapter_../escape"):
            with self.subTest(adapter_id=adapter_id), self.assertRaises(
                IdentityAdapterRegistryError
            ):
                IdentityAdapterRegistry().inspect(
                    adapter_id=adapter_id,
                    selected_profile_id=LOCAL_PROFILE,
                )

    def test_descriptor_drift_invalidates_independent_record_binding(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = root / "registry" / "security" / "identity_adapter_descriptors.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["adapters"][0]["title"] = "drifted descriptor title"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not bind the exact descriptor",
            ):
                self._inspect(project_root=root)

    def test_schema_valid_forged_verified_record_cannot_upgrade_pending_adapter(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            evidence = self._artifact(
                root,
                "tests/fixtures/identity_adapter_evidence.json",
                b'{"synthetic":"evidence"}\n',
            )
            review = self._artifact(
                root,
                "docs/reviews/identity_adapter_independent_review.json",
                b'{"verdict":"APPROVE"}\n',
            )
            registry_path = self._registry_path(root)
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            descriptor = registry["adapters"][0]
            registry["status"] = "VERIFIED_RUNTIME_ADAPTERS_PRESENT"
            descriptor["allowlist_status"] = "ALLOWLISTED_VERIFIED_FOR_RUNTIME"
            descriptor["runtime_eligible"] = True
            descriptor["implementation"]["implementation_status"] = "VERIFIED"
            descriptor["implementation"]["runtime_artifact"] = {
                "relative_path": "runtime/identity_adapters/macos_helper",
                "sha256": "a" * 64,
                "owner_uid": 501,
                "maximum_mode": "0755_NO_GROUP_OR_WORLD_WRITE",
                "code_signature_requirement": "identifier example.helper",
            }
            descriptor["authority"]["can_emit_verified_assertion"] = True
            payload = json.loads(self._record_path(root).read_text(encoding="utf-8"))
            payload["adapter_binding"]["descriptor_identity_sha256"] = (
                self._descriptor_identity(descriptor)
            )
            payload["verification_status"] = "VERIFIED_FOR_RUNTIME"
            payload["runtime_eligible"] = True
            payload["review_independence"] = "INDEPENDENT_REVIEW_COMPLETED"
            payload["reviewed_by"] = "independent_security_reviewer"
            payload["reviewed_at_utc"] = "2026-08-12T12:00:00Z"
            payload["review_artifact"] = review
            payload["blockers"] = []
            for check in payload["checks"]:
                check["status"] = "PASS"
                check["evidence_artifacts"] = [evidence]
            payload["authority"]["can_emit_verified_assertion"] = True
            self._record_path(root).write_text(json.dumps(payload), encoding="utf-8")
            descriptor["verification_record"]["record_sha256"] = hashlib.sha256(
                self._record_path(root).read_bytes()
            ).hexdigest()
            registry_path.write_text(json.dumps(registry), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "assertion verifier Runtime is not implemented",
            ):
                self._inspect(project_root=root)

    def test_missing_required_check_fails_exact_coverage(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = self._record_path(root)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["checks"][-1]["check_id"] = "NON_LOAD_BEARING_REPLACEMENT"
            self._write_record_and_repin(root, payload)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not cover exact required checks",
            ):
                self._inspect(project_root=root)

    def test_record_content_drift_breaks_descriptor_pin(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = self._record_path(root)
            path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "record hash does not match descriptor",
            ):
                self._inspect(project_root=root)

    def test_registry_runtime_status_cannot_disagree_with_descriptors(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = self._registry_path(root)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["status"] = "VERIFIED_RUNTIME_ADAPTERS_PRESENT"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not preserve allowlist semantics",
            ):
                self._inspect(project_root=root)

    def test_duplicate_adapter_id_fails_exact_selection(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = self._registry_path(root)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["adapters"].append(json.loads(json.dumps(payload["adapters"][0])))
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not exist exactly once",
            ):
                self._inspect(project_root=root)

    def test_missing_mandatory_invariant_fails_closed(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = self._registry_path(root)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["global_invariants"].remove(
                "CALLER_OR_LLM_CANNOT_SUBMIT_A_VERIFIED_ASSERTION"
            )
            payload["global_invariants"].append("NON_LOAD_BEARING_REPLACEMENT")
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not preserve allowlist semantics",
            ):
                self._inspect(project_root=root)

    def test_pending_record_requires_named_load_bearing_blockers(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            payload = json.loads(
                self._record_path(root).read_text(encoding="utf-8")
            )
            payload["blockers"] = ["INDEPENDENT_SECURITY_REVIEW_REQUIRED"]
            self._write_record_and_repin(root, payload)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not preserve default-deny semantics",
            ):
                self._inspect(project_root=root)

    def test_completed_review_requires_reviewer_time_and_artifact(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            payload = json.loads(
                self._record_path(root).read_text(encoding="utf-8")
            )
            payload["review_independence"] = "INDEPENDENT_REVIEW_COMPLETED"
            self._write_record_and_repin(root, payload)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "verification record violates Schema",
            ):
                self._inspect(project_root=root)

    def test_passed_check_evidence_hash_is_replayed(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            evidence = self._artifact(
                root,
                "tests/fixtures/identity_adapter_evidence.json",
                b'{"synthetic":"evidence"}\n',
            )
            evidence["sha256"] = "c" * 64
            payload = json.loads(
                self._record_path(root).read_text(encoding="utf-8")
            )
            payload["checks"][0]["status"] = "PASS"
            payload["checks"][0]["evidence_artifacts"] = [evidence]
            self._write_record_and_repin(root, payload)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "verification evidence hash does not match",
            ):
                self._inspect(project_root=root)

    def test_authentication_method_cannot_self_declare_stronger_assurance(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = self._registry_path(root)
            payload = json.loads(path.read_text(encoding="utf-8"))
            descriptor = payload["adapters"][0]
            descriptor["supported_profile_ids"] = [
                "identity_profile_remote_multi_user_0_1_0"
            ]
            descriptor["supported_deployment_modes"] = ["REMOTE_MULTI_USER"]
            descriptor["maximum_project_assurance"] = (
                "PHISHING_RESISTANT_MFA_AUTHENTICATED"
            )
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not satisfy the selected profile binding",
            ):
                IdentityAdapterRegistry(project_root=root).inspect(
                    adapter_id=ADAPTER_ID,
                    selected_profile_id="identity_profile_remote_multi_user_0_1_0",
                )

    def test_contract_hash_drift_fails_closed(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = root / "schemas" / "verified_identity_adapter_assertion.schema.json"
            path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "contract hash does not match",
            ):
                self._inspect(project_root=root)

    def test_verification_record_must_bind_exact_assertion_contract(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            payload = json.loads(
                self._record_path(root).read_text(encoding="utf-8")
            )
            payload["verified_contract_bindings"][0]["sha256"] = "b" * 64
            self._write_record_and_repin(root, payload)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "does not bind exact contracts",
            ):
                self._inspect(project_root=root)

    def test_symlink_and_hard_link_verification_records_fail_closed(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = (
                root
                / "registry"
                / "security"
                / "identity_adapter_verification_records"
                / "macos_local_authentication_0_1_0.json"
            )
            original = path.with_name("record_original.json")
            path.rename(original)
            path.symlink_to(original.name)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "symlink|read safely",
            ):
                self._inspect(project_root=root)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            records = (
                root / "registry" / "security" / "identity_adapter_verification_records"
            )
            original = records.with_name("identity_adapter_verification_records_real")
            records.rename(original)
            records.symlink_to(original.name, target_is_directory=True)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "read safely",
            ):
                self._inspect(project_root=root)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            schemas = root / "schemas"
            original = root / "schemas_real"
            schemas.rename(original)
            schemas.symlink_to(original.name, target_is_directory=True)
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "read safely",
            ):
                self._inspect(project_root=root)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self._copy_project_contracts(root)
            path = (
                root
                / "registry"
                / "security"
                / "identity_adapter_verification_records"
                / "macos_local_authentication_0_1_0.json"
            )
            os.link(path, path.with_name("record_hardlink.json"))
            with self.assertRaisesRegex(
                IdentityAdapterRegistryError,
                "single-link regular file",
            ):
                self._inspect(project_root=root)


if __name__ == "__main__":
    unittest.main()
