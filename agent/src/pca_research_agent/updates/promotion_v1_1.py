"""Deep promotion audit for the hardened optional lifelines verifier."""

from __future__ import annotations

import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.analysis.cbioportal import canonical_json_bytes
from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.lifelines_verifier import (
    APPROVED_CANDIDATE_ID,
    APPROVED_EVALUATION_SHA256,
    APPROVED_REVIEW_SHA256,
    APPROVED_VERIFIER_PROFILE_SHA256,
    APPROVED_VERIFIER_SCRIPT_SHA256,
    DISTRIBUTION_SHA256,
    PACKAGE_VERSION,
)
from pca_research_agent.analysis.lifelines_verifier_v1_1 import (
    CAPABILITY_ID,
    CAPABILITY_VERSION,
    DEPENDENCY_LOCK_SHA256,
    VENDOR_WHEEL_SHA256,
    WORKFLOW_ID,
    WORKFLOW_VERSION,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.updates.promotion import (
    VERIFICATION_ID_PATTERN,
    _load_json_object,
    _project_reference,
    _require_fields,
    _require_within,
    _run_reference,
    _write_once,
)
from pca_research_agent.updates.service import ControlledUpdateError
from pca_research_agent.updates.store import CandidateUpdateStore


class CapabilityPromotionAuditServiceV1_1:
    """Audit all identities and files before recording promotion of 0.1.1."""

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
        evaluation = self._store.load_evaluation(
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
            or evaluation.candidate_id != candidate_id
            or review.candidate_id != candidate_id
        ):
            raise ControlledUpdateError(
                "Promotion does not match the approved candidate, evaluation and review"
            )
        decision_path = (
            self._runs_root
            / task_id
            / "capability_updates"
            / candidate_id
            / "promotion_decision.json"
        )
        decision = _load_json_object(decision_path)
        _require_fields(
            decision,
            {
                "task_id": task_id,
                "candidate_id": candidate_id,
                "attempt_id": attempt_id,
                "review_id": review_id,
                "status": "APPROVED",
                "decision": "APPROVE",
                "authorizes_registry_change": True,
                "evaluation_sha256": evaluation_sha,
                "review_sha256": review_sha,
            },
            "promotion decision",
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
        _require_fields(
            primary_descriptor,
            {
                "capability_id": proposal.target_capability_id,
                "version": proposal.current_capability_version,
                "adapter": ("pca_research_agent.analysis.tp53_pfs.Tp53PfsSurvivalWorkflow"),
            },
            "primary R survival descriptor",
        )

        optional_descriptor_path = (
            self._project_root / "registry" / "capabilities" / "lifelines_cox_verifier_0_1_1.json"
        )
        optional_descriptor = _load_json_object(optional_descriptor_path)
        _require_fields(
            optional_descriptor,
            {
                "capability_id": CAPABILITY_ID,
                "version": CAPABILITY_VERSION,
                "maturity": "EXPERIMENTAL",
                "capability_class": "survival_result_verification",
                "distribution_mode": "ON_DEMAND",
                "adapter": (
                    "pca_research_agent.analysis.lifelines_verifier_v1_1."
                    "LifelinesCoxVerifierWorkflowV1_1"
                ),
                "workflow": "workflows/lifelines_cox_verifier_v1_1",
            },
            "optional descriptor",
        )
        workflow_path = (
            self._project_root / "workflows" / "lifelines_cox_verifier_v1_1" / "workflow.json"
        )
        workflow = _load_json_object(workflow_path)
        _require_fields(
            workflow,
            {
                "workflow_id": WORKFLOW_ID,
                "version": WORKFLOW_VERSION,
                "distribution_mode": "ON_DEMAND",
                "primary_implementation": "R survival",
                "dependency_lock_sha256": DEPENDENCY_LOCK_SHA256,
                "vendor_wheel_sha256": VENDOR_WHEEL_SHA256,
            },
            "workflow",
        )
        workflow_approval = workflow.get("approved_update")
        if not isinstance(workflow_approval, dict):
            raise ControlledUpdateError("Optional verifier workflow lacks approved update identity")
        _require_fields(
            workflow_approval,
            {
                "candidate_id": candidate_id,
                "package_version": PACKAGE_VERSION,
                "distribution_sha256": DISTRIBUTION_SHA256,
                "verifier_profile_sha256": APPROVED_VERIFIER_PROFILE_SHA256,
                "verifier_script_sha256": APPROVED_VERIFIER_SCRIPT_SHA256,
                "dependency_lock_sha256": DEPENDENCY_LOCK_SHA256,
            },
            "workflow approved update",
        )

        tool_path = self._project_root / "registry" / "tools" / "python_lifelines.json"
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
        dependency_lock_path = workflow_path.parent / "requirements.lock"
        vendor_wheel_path = (
            workflow_path.parent / "vendor" / "autograd_gamma-0.5.0-py3-none-any.whl"
        )
        if sha256_file(dependency_lock_path) != DEPENDENCY_LOCK_SHA256:
            raise ControlledUpdateError("Production dependency lock hash changed")
        if sha256_file(vendor_wheel_path) != VENDOR_WHEEL_SHA256:
            raise ControlledUpdateError("Production vendor wheel hash changed")

        project = tomllib.loads((self._project_root / "pyproject.toml").read_text(encoding="utf-8"))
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
            / "lifelines_verifier_v1_1.py"
        )
        manifest_schema_path = (
            self._project_root / "schemas" / "optional_cox_verifier_manifest_v1_1.schema.json"
        )
        promotion_schema_path = (
            self._project_root / "schemas" / "capability_promotion_manifest_v1_1.schema.json"
        )

        bundle = (
            self._runs_root
            / verification_task_id
            / "analyses"
            / analysis_id
            / "optional_verifiers"
            / "lifelines"
            / verification_id
        ).resolve()
        _require_directory_within(bundle, self._runs_root)
        verification_path = bundle / "optional_verifier_manifest.json"
        index_path = bundle / "artifact_index.json"
        verification = _load_json_object(verification_path)
        index = _load_json_object(index_path)
        _validate_json_schema(
            verification,
            _load_json_object(manifest_schema_path),
            "real optional verification",
        )
        _require_fields(
            verification,
            {
                "task_id": verification_task_id,
                "analysis_id": analysis_id,
                "verification_id": verification_id,
                "status": "PASS",
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "can_change_primary_result": False,
                "can_enter_claim_ledger": False,
            },
            "real optional verification",
        )
        verification_approval = verification.get("approved_update")
        if not isinstance(verification_approval, dict):
            raise ControlledUpdateError("Real verification lacks approved update identity")
        _require_fields(
            verification_approval,
            {
                "candidate_id": candidate_id,
                "evaluation_sha256": evaluation_sha,
                "review_sha256": review_sha,
                "verifier_profile_sha256": APPROVED_VERIFIER_PROFILE_SHA256,
                "verifier_script_sha256": APPROVED_VERIFIER_SCRIPT_SHA256,
            },
            "real verification approved update",
        )
        _validate_verification_bundle(
            bundle=bundle,
            runs_root=self._runs_root,
            manifest=verification,
            manifest_path=verification_path,
            index=index,
        )

        registry = CapabilityRegistry(self._project_root / "registry" / "capabilities")
        matches = [
            item
            for item in registry.capabilities()
            if item.capability_id == CAPABILITY_ID and item.version == CAPABILITY_VERSION
        ]
        if len(matches) != 1:
            raise ControlledUpdateError("Production Registry lacks the exact optional verifier")
        descriptor = matches[0]
        if (
            descriptor.distribution_mode.value != "ON_DEMAND"
            or descriptor.capability_class != "survival_result_verification"
        ):
            raise ControlledUpdateError("Production Registry optional verifier boundary is invalid")

        completed_at = datetime.now(UTC).isoformat()
        manifest = {
            "schema_version": "1.1.0",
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
                "promotion_schema": _project_reference(
                    promotion_schema_path,
                    self._project_root,
                ),
                "dependency_lock": _project_reference(
                    dependency_lock_path,
                    self._project_root,
                ),
                "vendor_dependency": _project_reference(
                    vendor_wheel_path,
                    self._project_root,
                ),
            },
            "real_verification": _run_reference(
                verification_path,
                self._runs_root,
            ),
            "real_verification_index": _run_reference(
                index_path,
                self._runs_root,
            ),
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
        _validate_json_schema(
            manifest,
            _load_json_object(promotion_schema_path),
            "promotion manifest",
        )
        candidate_directory = decision_path.parent
        output_path = candidate_directory / "promotion_manifest_0_1_1.json"
        _write_once(output_path, canonical_json_bytes(manifest))
        reference = _run_reference(output_path, self._runs_root)
        _write_once(
            candidate_directory / "promotion_artifact_index_0_1_1.json",
            canonical_json_bytes(
                {
                    "schema_version": "1.1.0",
                    "task_id": task_id,
                    "candidate_id": candidate_id,
                    "capability_version": CAPABILITY_VERSION,
                    "promotion": reference,
                }
            ),
        )
        return {"promotion": manifest, "artifact": reference}


def _require_directory_within(path: Path, root: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ControlledUpdateError("Verification bundle escapes runs root") from error
    if not path.is_dir():
        raise ControlledUpdateError(f"Verification bundle is missing: {path}")


def _validate_verification_bundle(
    *,
    bundle: Path,
    runs_root: Path,
    manifest: dict[str, Any],
    manifest_path: Path,
    index: dict[str, Any],
) -> None:
    bundle = bundle.resolve()
    runs_root = runs_root.resolve()
    manifest_path = manifest_path.resolve()
    _require_fields(
        index,
        {
            "schema_version": "1.1.0",
            "task_id": manifest["task_id"],
            "analysis_id": manifest["analysis_id"],
            "verification_id": manifest["verification_id"],
        },
        "real verification Artifact Index",
    )
    files = index.get("files")
    if not isinstance(files, list) or not files:
        raise ControlledUpdateError("Real verification Artifact Index lacks files")
    seen: set[str] = set()
    manifest_references: list[dict[str, Any]] = []
    indexed_artifacts: list[dict[str, Any]] = []
    for item in files:
        if not isinstance(item, dict):
            raise ControlledUpdateError("Real verification Artifact Index entry is invalid")
        relative_path = str(item.get("relative_path", ""))
        if not relative_path or relative_path in seen:
            raise ControlledUpdateError(
                "Real verification Artifact Index path is missing or duplicated"
            )
        seen.add(relative_path)
        path = (runs_root / relative_path).resolve()
        try:
            path.relative_to(bundle)
        except ValueError as error:
            raise ControlledUpdateError("Real verification Artifact escapes its bundle") from error
        if not path.is_file():
            raise ControlledUpdateError(f"Real verification Artifact is missing: {relative_path}")
        if sha256_file(path) != item.get("sha256") or path.stat().st_size != item.get("byte_size"):
            raise ControlledUpdateError(
                f"Real verification Artifact identity changed: {relative_path}"
            )
        if item.get("artifact_type") == "optional_cox_verifier_manifest":
            manifest_references.append(item)
            if path != manifest_path:
                raise ControlledUpdateError("Artifact Index points to the wrong verifier manifest")
        else:
            indexed_artifacts.append(item)
    if len(manifest_references) != 1:
        raise ControlledUpdateError("Artifact Index requires exactly one verifier manifest")
    manifest_artifacts = manifest.get("artifacts")
    if not isinstance(manifest_artifacts, list):
        raise ControlledUpdateError("Real verifier manifest lacks artifacts")
    if _canonical_artifacts(indexed_artifacts) != _canonical_artifacts(manifest_artifacts):
        raise ControlledUpdateError(
            "Verifier manifest artifacts do not exactly match its Artifact Index"
        )


def _canonical_artifacts(items: list[Any]) -> list[bytes]:
    if not all(isinstance(item, dict) for item in items):
        raise ControlledUpdateError("Artifact reference is invalid")
    return sorted(canonical_json_bytes(item) for item in items)


def _validate_json_schema(
    payload: dict[str, Any],
    schema: dict[str, Any],
    label: str,
) -> None:
    try:
        check_schema(schema)
    except Exception as error:
        raise ControlledUpdateError(f"{label} Schema is invalid") from error
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(payload), key=lambda item: item.json_path)
    if errors:
        first = errors[0]
        raise ControlledUpdateError(
            f"{label} failed Schema validation at {first.json_path}: {first.message}"
        )
