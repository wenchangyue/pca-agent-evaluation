"""Audit an approved Registry change and write an immutable promotion manifest."""

from __future__ import annotations

import json
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.cbioportal import canonical_json_bytes
from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.lifelines_verifier import (
    APPROVED_CANDIDATE_ID,
    APPROVED_EVALUATION_SHA256,
    APPROVED_REVIEW_SHA256,
    APPROVED_VERIFIER_PROFILE_SHA256,
    APPROVED_VERIFIER_SCRIPT_SHA256,
    CAPABILITY_ID,
    CAPABILITY_VERSION,
    DISTRIBUTION_SHA256,
    PACKAGE_VERSION,
    WORKFLOW_ID,
    WORKFLOW_VERSION,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.updates.service import ControlledUpdateError
from pca_research_agent.updates.store import CandidateUpdateStore

VERIFICATION_ID_PATTERN = re.compile(r"^verification_[0-9a-f]{16}$")


class CapabilityPromotionAuditService:
    """Verify an already applied optional-capability change; never edit Registry."""

    def __init__(
        self,
        *,
        project_root: Path,
        runs_root: Path,
    ) -> None:
        self._project_root = project_root.expanduser().resolve()
        self._runs_root = runs_root.expanduser().resolve()
        self._store = CandidateUpdateStore(self._runs_root)

    def finalize(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
        review_id: str,
        verification_task_id: str,
        analysis_id: str,
        verification_id: str,
    ) -> dict[str, Any]:
        if candidate_id != APPROVED_CANDIDATE_ID:
            raise ControlledUpdateError("Promotion candidate is not approved")
        if not VERIFICATION_ID_PATTERN.fullmatch(verification_id):
            raise ControlledUpdateError("Invalid verification_id")

        proposal = self._store.load_proposal(
            task_id=task_id,
            candidate_id=candidate_id,
        )
        self._store.load_evaluation(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        review = self._store.load_review(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
            review_id=review_id,
        )
        evaluation_sha = self._store.evaluation_sha256(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        review_sha = self._store.review_sha256(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
            review_id=review_id,
        )
        if (
            evaluation_sha != APPROVED_EVALUATION_SHA256
            or review_sha != APPROVED_REVIEW_SHA256
            or review.evaluation_sha256 != evaluation_sha
        ):
            raise ControlledUpdateError(
                "Promotion does not match the approved evaluation and review"
            )
        decision_path = (
            self._runs_root
            / task_id
            / "capability_updates"
            / candidate_id
            / "promotion_decision.json"
        )
        decision = _load_json_object(decision_path)
        if (
            decision.get("status") != "APPROVED"
            or decision.get("decision") != "APPROVE"
            or decision.get("authorizes_registry_change") is not True
            or decision.get("evaluation_sha256") != evaluation_sha
            or decision.get("review_sha256") != review_sha
            or decision.get("review_id") != review_id
        ):
            raise ControlledUpdateError(
                "Registry promotion requires the exact approving Decision"
            )

        primary_descriptor_path = (
            self._project_root / review.target_descriptor.relative_path
        ).resolve()
        _require_within(primary_descriptor_path, self._project_root)
        if sha256_file(primary_descriptor_path) != review.target_descriptor.sha256:
            raise ControlledUpdateError(
                "Primary R survival descriptor changed after candidate review"
            )
        primary_descriptor = _load_json_object(primary_descriptor_path)
        if (
            primary_descriptor.get("capability_id")
            != proposal.target_capability_id
            or primary_descriptor.get("version")
            != proposal.current_capability_version
            or primary_descriptor.get("adapter")
            != (
                "pca_research_agent.analysis.tp53_pfs."
                "Tp53PfsSurvivalWorkflow"
            )
        ):
            raise ControlledUpdateError(
                "Primary R survival Capability identity changed"
            )

        optional_descriptor_path = (
            self._project_root
            / "registry"
            / "capabilities"
            / "lifelines_cox_verifier.json"
        )
        optional_descriptor = _load_json_object(optional_descriptor_path)
        expected_descriptor = {
            "capability_id": CAPABILITY_ID,
            "version": CAPABILITY_VERSION,
            "maturity": "EXPERIMENTAL",
            "capability_class": "survival_result_verification",
            "distribution_mode": "ON_DEMAND",
            "adapter": (
                "pca_research_agent.analysis.lifelines_verifier."
                "LifelinesCoxVerifierWorkflow"
            ),
            "workflow": "workflows/lifelines_cox_verifier_v1",
        }
        _require_fields(optional_descriptor, expected_descriptor, "descriptor")

        workflow_path = (
            self._project_root
            / "workflows"
            / "lifelines_cox_verifier_v1"
            / "workflow.json"
        )
        workflow = _load_json_object(workflow_path)
        _require_fields(
            workflow,
            {
                "workflow_id": WORKFLOW_ID,
                "version": WORKFLOW_VERSION,
                "distribution_mode": "ON_DEMAND",
                "primary_implementation": "R survival",
            },
            "workflow",
        )
        approved_update = workflow.get("approved_update")
        if not isinstance(approved_update, dict):
            raise ControlledUpdateError(
                "Optional verifier workflow lacks approved update identity"
            )
        _require_fields(
            approved_update,
            {
                "candidate_id": candidate_id,
                "package_version": PACKAGE_VERSION,
                "distribution_sha256": DISTRIBUTION_SHA256,
                "verifier_profile_sha256": (
                    APPROVED_VERIFIER_PROFILE_SHA256
                ),
                "verifier_script_sha256": (
                    APPROVED_VERIFIER_SCRIPT_SHA256
                ),
            },
            "workflow approved update",
        )

        tool_path = (
            self._project_root
            / "registry"
            / "tools"
            / "python_lifelines.json"
        )
        tool = _load_json_object(tool_path)
        _require_fields(
            tool,
            {
                "tool_id": "python.lifelines",
                "distribution_mode": "ON_DEMAND",
                "approved_version": PACKAGE_VERSION,
                "approved_distribution_sha256": DISTRIBUTION_SHA256,
            },
            "tool",
        )
        project = tomllib.loads(
            (self._project_root / "pyproject.toml").read_text(encoding="utf-8")
        )
        dependencies = project.get("project", {}).get("dependencies", [])
        if not isinstance(dependencies, list) or any(
            "lifelines" in str(item).lower() for item in dependencies
        ):
            raise ControlledUpdateError(
                "lifelines must remain absent from default project dependencies"
            )
        adapter_path = (
            self._project_root
            / "src"
            / "pca_research_agent"
            / "analysis"
            / "lifelines_verifier.py"
        )
        manifest_schema_path = (
            self._project_root
            / "schemas"
            / "optional_cox_verifier_manifest.schema.json"
        )

        verification_path = (
            self._runs_root
            / verification_task_id
            / "analyses"
            / analysis_id
            / "optional_verifiers"
            / "lifelines"
            / verification_id
            / "optional_verifier_manifest.json"
        ).resolve()
        _require_within(verification_path, self._runs_root)
        verification = _load_json_object(verification_path)
        _require_fields(
            verification,
            {
                "status": "PASS",
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "can_change_primary_result": False,
                "can_enter_claim_ledger": False,
            },
            "real optional verification",
        )

        registry = CapabilityRegistry()
        matches = [
            item
            for item in registry.capabilities()
            if item.capability_id == CAPABILITY_ID
            and item.version == CAPABILITY_VERSION
        ]
        if len(matches) != 1:
            raise ControlledUpdateError(
                "Production Registry lacks the exact optional verifier"
            )
        descriptor = matches[0]
        if (
            descriptor.distribution_mode.value != "ON_DEMAND"
            or descriptor.capability_class != "survival_result_verification"
        ):
            raise ControlledUpdateError(
                "Production Registry optional verifier boundary is invalid"
            )

        completed_at = datetime.now(UTC).isoformat()
        manifest = {
            "schema_version": "1.0.0",
            "task_id": task_id,
            "candidate_id": candidate_id,
            "attempt_id": attempt_id,
            "review_id": review_id,
            "status": "COMPLETE",
            "completed_at_utc": completed_at,
            "decision": _run_reference(decision_path, self._runs_root),
            "approved_scope": {
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "maturity": "EXPERIMENTAL",
                "distribution_mode": "ON_DEMAND",
                "primary_implementation": "R survival",
            },
            "production_artifacts": {
                "primary_descriptor": _project_reference(
                    primary_descriptor_path,
                    self._project_root,
                ),
                "optional_descriptor": _project_reference(
                    optional_descriptor_path,
                    self._project_root,
                ),
                "workflow": _project_reference(
                    workflow_path,
                    self._project_root,
                ),
                "tool": _project_reference(tool_path, self._project_root),
                "runtime_adapter": _project_reference(
                    adapter_path,
                    self._project_root,
                ),
                "manifest_schema": _project_reference(
                    manifest_schema_path,
                    self._project_root,
                ),
            },
            "real_verification": _run_reference(
                verification_path,
                self._runs_root,
            ),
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
        candidate_directory = decision_path.parent
        output_path = candidate_directory / "promotion_manifest.json"
        _write_once(output_path, canonical_json_bytes(manifest))
        reference = _run_reference(output_path, self._runs_root)
        _write_once(
            candidate_directory / "promotion_artifact_index.json",
            canonical_json_bytes(
                {
                    "schema_version": "1.0.0",
                    "task_id": task_id,
                    "candidate_id": candidate_id,
                    "promotion": reference,
                }
            ),
        )
        return {"promotion": manifest, "artifact": reference}


def _require_fields(
    payload: dict[str, Any],
    expected: dict[str, Any],
    label: str,
) -> None:
    for field, value in expected.items():
        if payload.get(field) != value:
            raise ControlledUpdateError(
                f"Unexpected {label} field {field}"
            )


def _project_reference(path: Path, root: Path) -> dict[str, Any]:
    return {
        "scope": "PROJECT",
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "byte_size": path.stat().st_size,
    }


def _run_reference(path: Path, root: Path) -> dict[str, Any]:
    return {
        "scope": "RUNS",
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "byte_size": path.stat().st_size,
    }


def _require_within(path: Path, root: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ControlledUpdateError("Promotion Artifact path escapes root") from error
    if not path.is_file():
        raise ControlledUpdateError(f"Promotion Artifact is missing: {path}")


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ControlledUpdateError(
            f"Cannot read promotion Artifact: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise ControlledUpdateError("Promotion Artifact must be a JSON object")
    return payload


def _write_once(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        with path.open("xb") as handle:
            handle.write(content)
    except FileExistsError as error:
        raise ControlledUpdateError(
            f"Promotion Artifact already exists: {path}"
        ) from error
    os_mode = 0o600
    path.chmod(os_mode)
