from __future__ import annotations

import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jsonschema

from pca_research_agent import mcp_server
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.security.identity_assurance import (
    IdentityAssurancePolicyCatalog,
    IdentityAssurancePolicyCatalogError,
)
from pca_research_agent.security.identity_policy_selection import (
    IdentityPolicySelectionError,
    IdentityPolicySelectionValidator,
    _validate_compiled_semantics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_PROFILE = "identity_profile_local_single_user_0_1_0"
SHARED_PROFILE = "identity_profile_shared_workstation_0_1_0"
DEPLOYMENT = "deployment_test_dedicated_workstation"


class IdentityPolicySelectionTests(unittest.TestCase):
    def _preview(
        self,
        *,
        profile: str = LOCAL_PROFILE,
    ) -> dict[str, object]:
        return IdentityPolicySelectionValidator().preview(
            deployment_instance_id=DEPLOYMENT,
            selected_profile_id=profile,
        )

    def test_all_reference_profiles_preview_but_remain_inactive(self) -> None:
        catalog = IdentityAssurancePolicyCatalog().load()["catalog"]
        validator = IdentityPolicySelectionValidator()
        for profile in catalog["profiles"]:
            with self.subTest(profile=profile["profile_id"]):
                result = validator.preview(
                    deployment_instance_id=DEPLOYMENT,
                    selected_profile_id=profile["profile_id"],
                )
                proposal = result["proposal"]
                check = result["check"]
                self.assertEqual(
                    proposal["status"],
                    "PROPOSED_REFERENCE_PROFILE_NOT_ACTIVE",
                )
                self.assertEqual(
                    proposal["proposal_origin"],
                    "UNTRUSTED_CALLER_INPUT_NOT_OPERATOR_DECISION",
                )
                self.assertEqual(
                    proposal["deployment_instance_binding"]["binding_status"],
                    "CALLER_DECLARED_UNVERIFIED",
                )
                self.assertFalse(check["eligible_for_authenticated_operator_decision"])
                self.assertIsNone(check["active_profile_id"])
                self.assertEqual(
                    check["blockers"],
                    [
                        "VERIFIED_IDENTITY_ADAPTER_REQUIRED",
                        "AUTHENTICATED_OPERATOR_DECISION_REQUIRED",
                        "ACTIVE_POLICY_NOT_CREATED",
                    ],
                )
                downstream = {
                    key: value
                    for key, value in check["authority"].items()
                    if key != "can_present_selection_to_operator"
                }
                self.assertEqual(set(downstream.values()), {False})
                self.assertEqual(
                    result["persistence"],
                    {
                        "status": "NOT_PERSISTED",
                        "can_persist_selection_check": False,
                        "persistence_requires_verified_operator_gate": True,
                    },
                )

    def test_preview_is_deterministic_and_writes_nothing(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"PCA_RUNS_ROOT": str(root / "runs")}):
                first = CodexHostBridge.prepare_deployment_identity_policy_selection(
                    DEPLOYMENT,
                    LOCAL_PROFILE,
                )
                second = CodexHostBridge.prepare_deployment_identity_policy_selection(
                    DEPLOYMENT,
                    LOCAL_PROFILE,
                )
            self.assertEqual(first, second)
            self.assertEqual(list(root.iterdir()), [])
            self.assertFalse(
                first["required_next_input"]["operator_decision_accepted_now"]
            )
            self.assertFalse(
                first["required_next_input"][
                    "ordinary_user_or_llm_may_substitute_for_operator"
                ]
            )

    def test_profile_choice_is_exact_and_changes_check_identity(self) -> None:
        local = self._preview()
        shared = self._preview(profile=SHARED_PROFILE)
        self.assertNotEqual(
            local["check"]["identity_policy_selection_check_id"],
            shared["check"]["identity_policy_selection_check_id"],
        )
        self.assertEqual(
            shared["proposal"]["selected_profile_binding"]["deployment_mode"],
            "SHARED_WORKSTATION",
        )

    def test_invalid_instance_and_unknown_profile_fail(self) -> None:
        validator = IdentityPolicySelectionValidator()
        with self.assertRaisesRegex(
            IdentityPolicySelectionError,
            "Invalid deployment instance",
        ):
            validator.preview(
                deployment_instance_id="../shared",
                selected_profile_id=LOCAL_PROFILE,
            )
        with self.assertRaisesRegex(
            IdentityPolicySelectionError,
            "does not exist exactly once",
        ):
            validator.preview(
                deployment_instance_id=DEPLOYMENT,
                selected_profile_id="identity_profile_nonexistent_0_1_0",
            )

    def test_configured_credential_value_cannot_enter_preview(self) -> None:
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": DEPLOYMENT}),
            self.assertRaisesRegex(
                IdentityPolicySelectionError,
                "sensitive content",
            ),
        ):
            self._preview()

    def test_catalog_or_contract_drift_changes_preview_identity(self) -> None:
        for drift in ("catalog", "contract"):
            with self.subTest(drift=drift), TemporaryDirectory() as directory:
                project = _copy_security_project(Path(directory) / "project")
                validator = IdentityPolicySelectionValidator(project_root=project)
                first = validator.preview(
                    deployment_instance_id=DEPLOYMENT,
                    selected_profile_id=LOCAL_PROFILE,
                )
                if drift == "catalog":
                    path = (
                        project
                        / "registry"
                        / "security"
                        / "identity_assurance_policy_profiles.json"
                    )
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    payload["profiles"][0]["title"] = "Changed trusted source"
                else:
                    path = (
                        project
                        / "schemas"
                        / "verified_identity_adapter_assertion.schema.json"
                    )
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    payload["$comment"] = "Changed contract"
                path.write_text(json.dumps(payload), encoding="utf-8")
                second = validator.preview(
                    deployment_instance_id=DEPLOYMENT,
                    selected_profile_id=LOCAL_PROFILE,
                )
                self.assertNotEqual(
                    first["check"]["identity_policy_selection_check_id"],
                    second["check"]["identity_policy_selection_check_id"],
                )

    def test_catalog_symlink_and_hardlink_are_rejected(self) -> None:
        for attack in ("symlink", "hardlink"):
            with self.subTest(attack=attack), TemporaryDirectory() as directory:
                base = Path(directory)
                project = _copy_security_project(base / "project")
                catalog_path = (
                    project
                    / "registry"
                    / "security"
                    / "identity_assurance_policy_profiles.json"
                )
                original = base / "catalog.original.json"
                catalog_path.rename(original)
                if attack == "symlink":
                    catalog_path.symlink_to(original)
                else:
                    os.link(original, catalog_path)
                with self.assertRaises(IdentityAssurancePolicyCatalogError):
                    IdentityAssurancePolicyCatalog(project_root=project).load()

    def test_proposal_and_check_cross_bindings_fail_if_tampered(self) -> None:
        proposal, check = IdentityPolicySelectionValidator().compile(
            deployment_instance_id=DEPLOYMENT,
            selected_profile_id=LOCAL_PROFILE,
        )
        for target in ("proposal_authority", "check_catalog"):
            with self.subTest(target=target):
                changed_proposal = json.loads(json.dumps(proposal))
                changed_check = json.loads(json.dumps(check))
                if target == "proposal_authority":
                    changed_proposal["authority"]["can_activate_policy"] = True
                else:
                    changed_check["catalog_identity_sha256"] = "f" * 64
                with self.assertRaises(IdentityPolicySelectionError):
                    _validate_compiled_semantics(changed_proposal, changed_check)

    def test_future_contracts_require_verifier_and_closed_authority(self) -> None:
        assertion_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "verified_identity_adapter_assertion.schema.json"
            ).read_text(encoding="utf-8")
        )
        decision_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "deployment_identity_policy_operator_decision.schema.json"
            ).read_text(encoding="utf-8")
        )
        jsonschema.Draft202012Validator.check_schema(assertion_schema)
        jsonschema.Draft202012Validator.check_schema(decision_schema)
        self.assertIn("verifier_binding", assertion_schema["required"])
        decision = _future_operator_decision()
        jsonschema.validate(decision, decision_schema)
        for mutation in ("self_declared", "activate", "missing_time"):
            with self.subTest(mutation=mutation):
                changed = json.loads(json.dumps(decision))
                if mutation == "self_declared":
                    changed["decision_source"] = "SELF_DECLARED_UNVERIFIED"
                elif mutation == "activate":
                    changed["authority"]["can_activate_policy"] = True
                else:
                    changed.pop("decided_at_utc")
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(changed, decision_schema)

    def test_mcp_surface_has_preview_but_no_persistence_or_activation(self) -> None:
        tools = mcp_server.mcp._tool_manager._tools
        self.assertIn("prepare_deployment_identity_policy_selection", tools)
        self.assertNotIn(
            "get_current_deployment_identity_policy_selection_check",
            tools,
        )
        self.assertNotIn(
            "confirm_deployment_identity_policy_operator_decision",
            tools,
        )
        self.assertNotIn("activate_deployment_identity_policy", tools)


def _copy_security_project(project: Path) -> Path:
    shutil.copytree(PROJECT_ROOT / "schemas", project / "schemas")
    (project / "registry" / "security").mkdir(parents=True)
    shutil.copy2(
        PROJECT_ROOT
        / "registry"
        / "security"
        / "identity_assurance_policy_profiles.json",
        project
        / "registry"
        / "security"
        / "identity_assurance_policy_profiles.json",
    )
    return project


def _future_operator_decision() -> dict[str, object]:
    return {
        "schema_version": "0.1.0",
        "identity_policy_operator_decision_id": (
            "identity_policy_operator_decision_0123456789abcdef0123"
        ),
        "decision_identity_sha256": "a" * 64,
        "identity_policy_selection_check_id": (
            "identity_policy_selection_check_0123456789abcdef0123"
        ),
        "selection_check_sha256": "b" * 64,
        "deployment_instance_id": DEPLOYMENT,
        "selected_profile_id": LOCAL_PROFILE,
        "action": "SELECT_FOR_ACTIVATION_VALIDATION",
        "decision_reason": "Operator selected the dedicated local deployment profile.",
        "decided_at_utc": "2026-08-12T12:00:00+00:00",
        "assertion_expires_at_utc": "2026-08-12T12:05:00+00:00",
        "operator_subject": "operator-subject",
        "identity_adapter_assertion_id": (
            "identity_adapter_assertion_0123456789abcdef0123"
        ),
        "identity_adapter_assertion_sha256": "c" * 64,
        "decision_source": "VERIFIED_IDENTITY_ADAPTER_BOUND_OPERATOR_INPUT",
        "status": "SELECTED_FOR_ACTIVATION_VALIDATION",
        "next_stage": "SEPARATE_POLICY_ACTIVATION_VALIDATION",
        "authority": {
            "can_request_policy_activation_validation": True,
            "can_activate_policy": False,
            "can_revoke_policy": False,
            "can_assert_actor_authentication": False,
            "can_create_authenticated_successor_decision": False,
            "can_create_materialization_authorization": False,
            "can_materialize_work_node_completion": False,
            "can_append_work_node_event": False,
            "can_release_dependents": False,
            "can_start_coordinator": False,
        },
    }


if __name__ == "__main__":
    unittest.main()
