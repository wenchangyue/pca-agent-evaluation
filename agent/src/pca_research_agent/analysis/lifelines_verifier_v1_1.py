"""Hardened optional lifelines verifier with a fully hashed dependency closure."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx
from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.analysis.cbioportal import canonical_json_bytes
from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.lifelines_verifier import (
    ANALYSIS_ID_PATTERN,
    APPROVED_CANDIDATE_ID,
    APPROVED_EVALUATION_SHA256,
    APPROVED_REVIEW_SHA256,
    APPROVED_VERIFIER_PROFILE_SHA256,
    APPROVED_VERIFIER_SCRIPT_SHA256,
    DISTRIBUTION_FILENAME,
    DISTRIBUTION_SHA256,
    MAX_INDEX_BYTES,
    MAX_WHEEL_BYTES,
    PACKAGE_INDEX_URL,
    PACKAGE_NAME,
    PACKAGE_VERSION,
    _compare_public,
    _load_approved_source,
    _load_json_object,
    _read_statistics_row,
    _verify_output_bundle,
    locate_approved_lifelines_verifier_script,
)
from pca_research_agent.analysis.spop_erg import (
    AnalysisWorkflowError,
    _reference_existing,
    _validate_task_id,
    _write_artifact,
    _write_private,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    ensure_private_directory_chain,
)
from pca_research_agent.schema_validation import check_schema

CAPABILITY_ID = "pca.survival.cox_lifelines_verifier"
CAPABILITY_VERSION = "0.1.1"
WORKFLOW_ID = CAPABILITY_ID
WORKFLOW_VERSION = CAPABILITY_VERSION
DEPENDENCY_LOCK_FILENAME = "requirements.lock"
DEPENDENCY_LOCK_SHA256 = "e7698ee233aa4178f9680ff9f45e0b780b8f6ee728fa45aa85c76b0f7687e055"
VENDOR_PACKAGE_NAME = "autograd-gamma"
VENDOR_PACKAGE_VERSION = "0.5.0"
VENDOR_WHEEL_FILENAME = "autograd_gamma-0.5.0-py3-none-any.whl"
VENDOR_WHEEL_SHA256 = "eea068a4364460de8e9918c7eb6dbdaad8f1a8ddcba0e30ea8a69138d58c61ff"
VENDOR_SOURCE_SDIST_SHA256 = "f27abb7b8bb9cffc8badcbf59f3fe44a9db39e124ecacf1992b6d952934ac9c4"
EXPECTED_PACKAGE_VERSIONS = {
    "autograd": "1.9.1",
    "autograd-gamma": VENDOR_PACKAGE_VERSION,
    "contourpy": "1.3.3",
    "cycler": "0.12.1",
    "fonttools": "4.63.0",
    "formulaic": "1.2.2",
    "interface-meta": "2.0.1",
    "kiwisolver": "1.5.0",
    "lifelines": PACKAGE_VERSION,
    "matplotlib": "3.11.1",
    "narwhals": "2.24.0",
    "numpy": "2.5.1",
    "packaging": "26.2",
    "pandas": "2.3.3",
    "pillow": "12.3.0",
    "pyparsing": "3.3.2",
    "python-dateutil": "2.9.0.post0",
    "pytz": "2026.3.post1",
    "scipy": "1.18.0",
    "six": "1.17.0",
    "typing-extensions": "4.16.0",
    "tzdata": "2026.3",
    "wrapt": "2.3.0",
}


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    stdout: bytes
    stderr: bytes


class CommandRunner(Protocol):
    def __call__(
        self,
        argv: tuple[str, ...],
        *,
        timeout_seconds: int = 180,
    ) -> CommandResult: ...


class HttpClient(Protocol):
    def get(self, url: str) -> Any: ...


class HttpClientContext(Protocol):
    def __enter__(self) -> HttpClient: ...

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None: ...


@dataclass(frozen=True, slots=True)
class RuntimeExecutionV1_1:
    observed_package_version: str
    verified_distribution_sha256: str
    distribution_path: Path
    dependency_lock_path: Path
    vendor_wheel_path: Path
    environment_inventory_path: Path
    output_path: Path
    log_paths: tuple[Path, ...]


class CoxVerifierRuntimeV1_1(Protocol):
    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecutionV1_1: ...


class IsolatedLifelinesRuntimeV1_1:
    """Run the approved wheel with a complete, hash-enforced dependency set."""

    def __init__(
        self,
        *,
        dependency_lock_path: Path | None = None,
        vendor_wheel_path: Path | None = None,
        http_client_factory: Callable[[], HttpClientContext] | None = None,
        command_runner: CommandRunner | None = None,
        uv_locator: Callable[[str], str | None] = shutil.which,
    ) -> None:
        workflow_root = locate_default_lifelines_verifier_workflow_v1_1()
        self._dependency_lock_path = (
            (dependency_lock_path or workflow_root / DEPENDENCY_LOCK_FILENAME)
            .expanduser()
            .resolve()
        )
        self._vendor_wheel_path = (
            (vendor_wheel_path or workflow_root / "vendor" / VENDOR_WHEEL_FILENAME)
            .expanduser()
            .resolve()
        )
        self._http_client_factory = http_client_factory or _default_http_client_factory
        self._command_runner = command_runner or _run_command
        self._uv_locator = uv_locator

    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecutionV1_1:
        self._validate_local_dependencies()
        distribution_path = self._download_distribution(workspace)
        environment_directory = workspace / "environment"
        log_directory = workspace / "logs"
        output_path = workspace / "results" / "lifelines_results.json"
        environment_directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        log_directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        output_path.parent.mkdir(parents=True, exist_ok=False, mode=0o700)
        dependency_lock = environment_directory / DEPENDENCY_LOCK_FILENAME
        vendor_wheel = environment_directory / VENDOR_WHEEL_FILENAME
        inventory_path = environment_directory / "installed_packages.json"
        _write_private(dependency_lock, self._dependency_lock_path.read_bytes())
        _write_private(vendor_wheel, self._vendor_wheel_path.read_bytes())
        log_paths: list[Path] = []

        uv = self._uv_locator("uv")
        if uv is None:
            raise AnalysisWorkflowError("uv is required for the on-demand lifelines verifier")
        with tempfile.TemporaryDirectory(prefix="pca-lifelines-verifier-v1-1-") as temp_dir:
            environment = Path(temp_dir) / "venv"
            create = self._run(
                (uv, "venv", "--python", sys.executable, str(environment)),
                stage="isolated environment creation",
            )
            log_paths.extend(_write_command_logs(log_directory, "create", create))
            candidate_python = _environment_python(environment)

            dependency_install = self._run(
                (
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(candidate_python),
                    "--require-hashes",
                    "--only-binary",
                    ":all:",
                    "--no-deps",
                    "--requirements",
                    str(dependency_lock),
                ),
                stage="hash-locked dependency installation",
                timeout_seconds=300,
            )
            log_paths.extend(
                _write_command_logs(
                    log_directory,
                    "install_dependencies",
                    dependency_install,
                )
            )
            vendor_install = self._run(
                (
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(candidate_python),
                    "--no-deps",
                    str(vendor_wheel),
                ),
                stage="pinned vendor wheel installation",
                timeout_seconds=300,
            )
            log_paths.extend(_write_command_logs(log_directory, "install_vendor", vendor_install))
            lifelines_install = self._run(
                (
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(candidate_python),
                    "--no-deps",
                    str(distribution_path),
                ),
                stage="pinned lifelines wheel installation",
                timeout_seconds=300,
            )
            log_paths.extend(
                _write_command_logs(
                    log_directory,
                    "install_lifelines",
                    lifelines_install,
                )
            )
            check = self._run(
                (uv, "pip", "check", "--python", str(candidate_python)),
                stage="isolated environment dependency check",
            )
            log_paths.extend(_write_command_logs(log_directory, "check", check))
            inventory = self._run(
                (
                    uv,
                    "pip",
                    "list",
                    "--python",
                    str(candidate_python),
                    "--format",
                    "json",
                ),
                stage="isolated environment inventory",
            )
            observed_versions = _parse_and_validate_inventory(inventory.stdout)
            _write_private(
                inventory_path,
                canonical_json_bytes(
                    {
                        "schema_version": "1.0.0",
                        "packages": [
                            {"name": name, "version": version}
                            for name, version in sorted(observed_versions.items())
                        ],
                    }
                ),
            )
            version = self._run(
                (
                    str(candidate_python),
                    "-c",
                    (
                        "import json, lifelines; "
                        "print(json.dumps({'version': lifelines.__version__}))"
                    ),
                ),
                stage="lifelines import",
            )
            observed_version = _parse_lifelines_version(version.stdout)
            verify = self._run(
                (
                    str(candidate_python),
                    str(verifier_script),
                    "--mode",
                    "public",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                ),
                stage="lifelines Cox verification",
            )
            log_paths.extend(_write_command_logs(log_directory, "lifelines_verifier", verify))

        return RuntimeExecutionV1_1(
            observed_package_version=observed_version,
            verified_distribution_sha256=sha256_file(distribution_path),
            distribution_path=distribution_path,
            dependency_lock_path=dependency_lock,
            vendor_wheel_path=vendor_wheel,
            environment_inventory_path=inventory_path,
            output_path=output_path,
            log_paths=tuple(log_paths),
        )

    def _validate_local_dependencies(self) -> None:
        if (
            not self._dependency_lock_path.is_file()
            or sha256_file(self._dependency_lock_path) != DEPENDENCY_LOCK_SHA256
        ):
            raise AnalysisWorkflowError("Dependency lock does not match the approved SHA-256")
        if (
            not self._vendor_wheel_path.is_file()
            or sha256_file(self._vendor_wheel_path) != VENDOR_WHEEL_SHA256
        ):
            raise AnalysisWorkflowError(
                "Vendor dependency wheel does not match the approved SHA-256"
            )

    def _download_distribution(self, workspace: Path) -> Path:
        try:
            with self._http_client_factory() as client:
                response = client.get(PACKAGE_INDEX_URL)
                response.raise_for_status()
                if len(response.content) > MAX_INDEX_BYTES:
                    raise AnalysisWorkflowError("PyPI metadata response is too large")
                try:
                    metadata = response.json()
                except (json.JSONDecodeError, ValueError) as error:
                    raise AnalysisWorkflowError(
                        "PyPI metadata response is not valid JSON"
                    ) from error
                files = metadata.get("urls") if isinstance(metadata, dict) else None
                if not isinstance(files, list):
                    raise AnalysisWorkflowError("PyPI metadata lacks distribution files")
                matches = [
                    item
                    for item in files
                    if isinstance(item, dict)
                    and item.get("filename") == DISTRIBUTION_FILENAME
                    and item.get("packagetype") == "bdist_wheel"
                    and item.get("yanked") is False
                    and isinstance(item.get("digests"), dict)
                    and item["digests"].get("sha256") == DISTRIBUTION_SHA256
                ]
                if len(matches) != 1:
                    raise AnalysisWorkflowError(
                        "Pinned wheel is absent, duplicated, yanked or hash-mismatched"
                    )
                distribution_url = str(matches[0].get("url", ""))
                parsed = urlparse(distribution_url)
                if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org":
                    raise AnalysisWorkflowError(
                        "Pinned wheel must come from files.pythonhosted.org"
                    )
                wheel = client.get(distribution_url)
                wheel.raise_for_status()
                if len(wheel.content) > MAX_WHEEL_BYTES:
                    raise AnalysisWorkflowError("Pinned wheel is too large")
        except httpx.HTTPError as error:
            raise AnalysisWorkflowError("Pinned lifelines distribution download failed") from error
        if hashlib.sha256(wheel.content).hexdigest() != DISTRIBUTION_SHA256:
            raise AnalysisWorkflowError("Downloaded wheel failed pinned SHA-256")
        directory = workspace / "distribution"
        directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        path = directory / DISTRIBUTION_FILENAME
        _write_private(path, wheel.content)
        return path

    def _run(
        self,
        argv: tuple[str, ...],
        *,
        stage: str,
        timeout_seconds: int = 180,
    ) -> CommandResult:
        try:
            result = self._command_runner(
                argv,
                timeout_seconds=timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise AnalysisWorkflowError(f"{stage} could not run") from error
        if result.returncode != 0:
            tail = result.stderr.decode("utf-8", errors="replace")[-1000:]
            raise AnalysisWorkflowError(
                f"{stage} failed with exit code {result.returncode}: {tail}"
            )
        return result


class LifelinesCoxVerifierWorkflowV1_1:
    """Cross-check an approved R result with the hardened runtime."""

    def __init__(
        self,
        *,
        runtime: CoxVerifierRuntimeV1_1 | None = None,
        workflow_root: Path | None = None,
        verifier_script: Path | None = None,
        manifest_schema_path: Path | None = None,
    ) -> None:
        self._workflow_root = (
            (workflow_root or locate_default_lifelines_verifier_workflow_v1_1())
            .expanduser()
            .resolve()
        )
        self._runtime = runtime or IsolatedLifelinesRuntimeV1_1(
            dependency_lock_path=self._workflow_root / DEPENDENCY_LOCK_FILENAME,
            vendor_wheel_path=(self._workflow_root / "vendor" / VENDOR_WHEEL_FILENAME),
        )
        self._verifier_script = (
            (verifier_script or locate_approved_lifelines_verifier_script()).expanduser().resolve()
        )
        self._manifest_schema_path = (
            (manifest_schema_path or locate_optional_manifest_schema_v1_1()).expanduser().resolve()
        )

    def run(
        self,
        *,
        task_id: str,
        analysis_id: str,
        runs_root: Path,
        verification_id: str | None = None,
        attempt_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        _validate_task_id(task_id)
        if not ANALYSIS_ID_PATTERN.fullmatch(analysis_id):
            raise AnalysisWorkflowError("Invalid analysis_id")
        if (verification_id is None) != (attempt_context is None):
            raise AnalysisWorkflowError(
                "verification_id and attempt_context must be supplied together"
            )
        if verification_id is not None and re.fullmatch(
            r"verification_[0-9a-f]{16}", verification_id
        ) is None:
            raise AnalysisWorkflowError("Invalid verification_id")
        runs_root = runs_root.expanduser().resolve()
        source = _load_approved_source(
            runs_root=runs_root,
            task_id=task_id,
            analysis_id=analysis_id,
        )
        contract = _load_json_object(self._workflow_root / "workflow.json")
        _validate_contract(contract)
        _require_sha(
            self._workflow_root / DEPENDENCY_LOCK_FILENAME,
            DEPENDENCY_LOCK_SHA256,
            "Dependency lock",
        )
        _require_sha(
            self._workflow_root / "vendor" / VENDOR_WHEEL_FILENAME,
            VENDOR_WHEEL_SHA256,
            "Vendor dependency wheel",
        )
        _require_sha(
            self._verifier_script,
            APPROVED_VERIFIER_SCRIPT_SHA256,
            "lifelines verifier script",
        )
        schema = _load_json_object(self._manifest_schema_path)
        try:
            check_schema(schema)
        except Exception as error:
            raise AnalysisWorkflowError("Optional verifier manifest Schema is invalid") from error

        created_at = datetime.now(UTC).isoformat()
        verification_id = verification_id or (
            "verification_"
            + hashlib.sha256(
                (
                    f"{task_id}|{analysis_id}|{CAPABILITY_ID}|{CAPABILITY_VERSION}|{created_at}"
                ).encode()
            ).hexdigest()[:16]
        )
        target = (
            runs_root
            / task_id
            / "analyses"
            / analysis_id
            / "optional_verifiers"
            / "lifelines"
            / verification_id
        )
        approved_analysis_root = runs_root / task_id / "analyses" / analysis_id
        ensure_private_directory_chain(
            approved_analysis_root,
            target.parent,
            error_type=AnalysisWorkflowError,
            invalid_directory_message=(
                "Optional verifier result directory is untrusted"
            ),
            create=True,
        )
        result_lock = FileLock(
            target.parent / f".{verification_id}.lock",
            error_type=AnalysisWorkflowError,
            invalid_lock_message="Optional verifier result lock is untrusted",
        )
        result_lock.__enter__()
        if target.exists():
            try:
                if attempt_context is None:
                    raise AnalysisWorkflowError(
                        f"Optional verifier bundle already exists: {target.name}"
                    )
                return _load_existing_context_bound_result(
                    target=target,
                    runs_root=runs_root,
                    task_id=task_id,
                    analysis_id=analysis_id,
                    verification_id=verification_id,
                    attempt_context=attempt_context,
                    schema=schema,
                )
            finally:
                result_lock.__exit__(None, None, None)

        staging: Path | None = None
        try:
            staging = Path(
                tempfile.mkdtemp(prefix=f".{verification_id}.", dir=target.parent)
            )
            os.chmod(staging, 0o700)
            relative_prefix = target.relative_to(runs_root)
            artifacts = [
                _write_artifact(
                    staging=staging,
                    relative_prefix=relative_prefix,
                    relative_within_bundle=Path("workflow") / "workflow.json",
                    content=canonical_json_bytes(contract),
                    artifact_type="optional_verifier_workflow_contract",
                    media_type="application/json",
                ),
                _write_artifact(
                    staging=staging,
                    relative_prefix=relative_prefix,
                    relative_within_bundle=(Path("code") / "lifelines_cox_crosscheck.py"),
                    content=self._verifier_script.read_bytes(),
                    artifact_type="optional_verifier_code_snapshot",
                    media_type="text/x-python",
                ),
            ]
            if attempt_context is not None:
                artifacts.append(
                    _write_artifact(
                        staging=staging,
                        relative_prefix=relative_prefix,
                        relative_within_bundle=(
                            Path("plan") / "dependent_attempt_context.json"
                        ),
                        content=canonical_json_bytes(dict(attempt_context)),
                        artifact_type="dependent_work_node_attempt_context",
                        media_type="application/json",
                    )
                )
            execution = self._runtime.execute(
                input_path=source["input_path"],
                verifier_script=staging / "code" / "lifelines_cox_crosscheck.py",
                workspace=staging,
            )
            if execution.observed_package_version != PACKAGE_VERSION:
                raise AnalysisWorkflowError(
                    "Installed lifelines version does not match the approved version"
                )
            if execution.verified_distribution_sha256 != DISTRIBUTION_SHA256:
                raise AnalysisWorkflowError(
                    "Runtime distribution does not match the approved wheel"
                )
            artifact_specs = (
                (
                    execution.distribution_path,
                    "candidate_distribution",
                    "application/zip",
                ),
                (
                    execution.dependency_lock_path,
                    "candidate_dependency_lock",
                    "text/plain",
                ),
                (
                    execution.vendor_wheel_path,
                    "candidate_vendor_dependency",
                    "application/zip",
                ),
                (
                    execution.environment_inventory_path,
                    "candidate_environment_inventory",
                    "application/json",
                ),
                (
                    execution.output_path,
                    "optional_cox_verifier_output",
                    "application/json",
                ),
                *((path, "command_log", "text/plain") for path in execution.log_paths),
            )
            for path, artifact_type, media_type in artifact_specs:
                if not path.is_file():
                    raise AnalysisWorkflowError(f"Optional verifier output is missing: {path.name}")
                artifacts.append(
                    _reference_existing(
                        path=path,
                        relative_prefix=relative_prefix,
                        relative_within_bundle=path.relative_to(staging),
                        artifact_type=artifact_type,
                        media_type=media_type,
                    )
                )

            observed = _load_json_object(execution.output_path)
            reference = _read_statistics_row(source["statistics_path"])
            passed, comparison = _compare_public(observed, reference)
            completed_at = datetime.now(UTC).isoformat()
            manifest = {
                "schema_version": "1.1.0",
                "task_id": task_id,
                "analysis_id": analysis_id,
                "verification_id": verification_id,
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "workflow_id": WORKFLOW_ID,
                "workflow_version": WORKFLOW_VERSION,
                "status": "PASS" if passed else "BLOCKED",
                "created_at_utc": created_at,
                "completed_at_utc": completed_at,
                "source_final_manifest": source["final_reference"],
                "source_stage_manifest": source["stage_reference"],
                "source_input": source["input_reference"],
                "source_statistics": source["statistics_reference"],
                "approved_update": {
                    "candidate_id": APPROVED_CANDIDATE_ID,
                    "evaluation_sha256": APPROVED_EVALUATION_SHA256,
                    "review_sha256": APPROVED_REVIEW_SHA256,
                    "verifier_profile_sha256": APPROVED_VERIFIER_PROFILE_SHA256,
                    "verifier_script_sha256": APPROVED_VERIFIER_SCRIPT_SHA256,
                },
                "runtime_environment": {
                    "python_version": platform.python_version(),
                    "python_implementation": platform.python_implementation(),
                    "package_name": PACKAGE_NAME,
                    "package_version": execution.observed_package_version,
                    "distribution_filename": DISTRIBUTION_FILENAME,
                    "distribution_sha256": DISTRIBUTION_SHA256,
                    "distribution_mode": "ON_DEMAND",
                    "dependency_lock_sha256": DEPENDENCY_LOCK_SHA256,
                    "dependency_lock_enforced": True,
                    "dependency_install_no_deps": True,
                    "lifelines_install_no_deps": True,
                    "vendor_dependency": {
                        "package_name": VENDOR_PACKAGE_NAME,
                        "package_version": VENDOR_PACKAGE_VERSION,
                        "wheel_filename": VENDOR_WHEEL_FILENAME,
                        "wheel_sha256": VENDOR_WHEEL_SHA256,
                        "source_sdist_sha256": VENDOR_SOURCE_SDIST_SHA256,
                    },
                },
                "comparison": comparison,
                "observed_results": observed,
                "artifacts": [item.to_dict() for item in artifacts],
                "is_optional_cross_implementation_check": True,
                "can_change_primary_result": False,
                "can_enter_claim_ledger": False,
            }
            _validate_manifest(manifest, schema)
            manifest_reference = _write_artifact(
                staging=staging,
                relative_prefix=relative_prefix,
                relative_within_bundle=Path("optional_verifier_manifest.json"),
                content=canonical_json_bytes(manifest),
                artifact_type="optional_cox_verifier_manifest",
                media_type="application/json",
            )
            _write_private(
                staging / "artifact_index.json",
                canonical_json_bytes(
                    {
                        "schema_version": "1.1.0",
                        "task_id": task_id,
                        "analysis_id": analysis_id,
                        "verification_id": verification_id,
                        "created_at_utc": completed_at,
                        "files": [
                            *[item.to_dict() for item in artifacts],
                            manifest_reference.to_dict(),
                        ],
                    }
                ),
            )
            os.replace(staging, target)
            _verify_output_bundle(target=target, runs_root=runs_root)
            return manifest
        except Exception:
            if staging is not None and staging.exists():
                shutil.rmtree(staging)
            raise
        finally:
            result_lock.__exit__(None, None, None)


def _load_existing_context_bound_result(
    *,
    target: Path,
    runs_root: Path,
    task_id: str,
    analysis_id: str,
    verification_id: str,
    attempt_context: Mapping[str, Any],
    schema: Mapping[str, Any],
) -> dict[str, Any]:
    """Adopt only a complete bundle carrying the exact frozen attempt context."""

    if target.is_symlink() or not target.is_dir():
        raise AnalysisWorkflowError("Optional verifier deterministic target is untrusted")
    _verify_output_bundle(target=target, runs_root=runs_root)
    index = _load_json_object(target / "artifact_index.json")
    if (
        index.get("schema_version") != "1.1.0"
        or index.get("task_id") != task_id
        or index.get("analysis_id") != analysis_id
        or index.get("verification_id") != verification_id
    ):
        raise AnalysisWorkflowError("Optional verifier index identity mismatch")
    manifest = _load_json_object(target / "optional_verifier_manifest.json")
    if (
        manifest.get("task_id") != task_id
        or manifest.get("analysis_id") != analysis_id
        or manifest.get("verification_id") != verification_id
        or manifest.get("status") not in {"PASS", "BLOCKED"}
    ):
        raise AnalysisWorkflowError("Optional verifier manifest identity mismatch")
    _validate_manifest(manifest, dict(schema))

    relative_context = (
        target.relative_to(runs_root) / "plan" / "dependent_attempt_context.json"
    ).as_posix()
    expected_context_bytes = canonical_json_bytes(dict(attempt_context))
    context_path = target / "plan" / "dependent_attempt_context.json"
    if (
        context_path.is_symlink()
        or not context_path.is_file()
        or context_path.read_bytes() != expected_context_bytes
    ):
        raise AnalysisWorkflowError("Optional verifier attempt context mismatch")
    context_references = [
        item
        for item in manifest.get("artifacts", [])
        if isinstance(item, Mapping)
        and item.get("artifact_type") == "dependent_work_node_attempt_context"
    ]
    if len(context_references) != 1:
        raise AnalysisWorkflowError("Optional verifier context Artifact is ambiguous")
    context_reference = context_references[0]
    if (
        context_reference.get("relative_path") != relative_context
        or context_reference.get("sha256")
        != hashlib.sha256(expected_context_bytes).hexdigest()
        or context_reference.get("byte_size") != len(expected_context_bytes)
        or context_reference.get("media_type") != "application/json"
    ):
        raise AnalysisWorkflowError("Optional verifier context Artifact is untrusted")
    return manifest


def load_context_bound_lifelines_verifier_result_v1_1(
    *,
    task_id: str,
    analysis_id: str,
    runs_root: Path,
    verification_id: str,
    attempt_context: Mapping[str, Any],
) -> dict[str, Any]:
    """Read and verify an exact Plan-bound result without constructing a workflow."""

    _validate_task_id(task_id)
    if not ANALYSIS_ID_PATTERN.fullmatch(analysis_id) or re.fullmatch(
        r"verification_[0-9a-f]{16}", verification_id
    ) is None:
        raise AnalysisWorkflowError("Invalid deterministic verifier identity")
    root = runs_root.expanduser().resolve()
    schema = _load_json_object(locate_optional_manifest_schema_v1_1())
    target = (
        root
        / task_id
        / "analyses"
        / analysis_id
        / "optional_verifiers"
        / "lifelines"
        / verification_id
    )
    if not target.exists():
        raise AnalysisWorkflowError("Optional verifier deterministic target is absent")
    return _load_existing_context_bound_result(
        target=target,
        runs_root=root,
        task_id=task_id,
        analysis_id=analysis_id,
        verification_id=verification_id,
        attempt_context=attempt_context,
        schema=schema,
    )


def locate_default_lifelines_verifier_workflow_v1_1() -> Path:
    return _locate_project_file(
        Path("workflows") / "lifelines_cox_verifier_v1_1" / "workflow.json"
    ).parent


def locate_optional_manifest_schema_v1_1() -> Path:
    return resource_root() / "schemas" / "optional_cox_verifier_manifest_v1_1.schema.json"


def _locate_project_file(relative: Path) -> Path:
    candidates = [Path.cwd() / relative]
    module_path = Path(__file__).resolve()
    candidates.extend(parent / relative for parent in module_path.parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AnalysisWorkflowError(f"Could not locate {relative}")


def _default_http_client_factory() -> AbstractContextManager[httpx.Client]:
    return httpx.Client(timeout=30.0, follow_redirects=False)


def _run_command(
    argv: tuple[str, ...],
    *,
    timeout_seconds: int = 180,
) -> CommandResult:
    completed = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        timeout=timeout_seconds,
    )
    return CommandResult(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _write_command_logs(
    directory: Path,
    stem: str,
    command: CommandResult,
) -> tuple[Path, Path]:
    stdout_path = directory / f"{stem}.stdout.txt"
    stderr_path = directory / f"{stem}.stderr.txt"
    _write_private(stdout_path, command.stdout)
    _write_private(stderr_path, command.stderr)
    return stdout_path, stderr_path


def _environment_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def _normalise_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_and_validate_inventory(content: bytes) -> dict[str, str]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise AnalysisWorkflowError(
            "Isolated environment inventory returned invalid JSON"
        ) from error
    if not isinstance(payload, list):
        raise AnalysisWorkflowError("Isolated environment inventory must be a list")
    observed: dict[str, str] = {}
    for item in payload:
        if not isinstance(item, dict):
            raise AnalysisWorkflowError("Isolated environment inventory entry is invalid")
        name = _normalise_package_name(str(item.get("name", "")))
        version = str(item.get("version", ""))
        if not name or not version or name in observed:
            raise AnalysisWorkflowError(
                "Isolated environment inventory contains an invalid package"
            )
        observed[name] = version
    if observed != EXPECTED_PACKAGE_VERSIONS:
        raise AnalysisWorkflowError(
            "Installed package inventory does not match the approved dependency closure"
        )
    return observed


def _parse_lifelines_version(content: bytes) -> str:
    try:
        payload = json.loads(content)
        version = str(payload["version"])
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise AnalysisWorkflowError("lifelines version command returned invalid JSON") from error
    return version


def _require_sha(path: Path, expected: str, label: str) -> None:
    if not path.is_file() or sha256_file(path) != expected:
        raise AnalysisWorkflowError(f"{label} does not match the approved SHA-256")


def _validate_contract(contract: dict[str, Any]) -> None:
    expected = {
        "schema_version": "1.1.0",
        "workflow_id": WORKFLOW_ID,
        "version": WORKFLOW_VERSION,
        "maturity": "EXPERIMENTAL",
        "distribution_mode": "ON_DEMAND",
        "primary_implementation": "R survival",
        "dependency_lock_sha256": DEPENDENCY_LOCK_SHA256,
        "vendor_wheel_sha256": VENDOR_WHEEL_SHA256,
    }
    for field, value in expected.items():
        if contract.get(field) != value:
            raise AnalysisWorkflowError(f"Optional verifier contract has unexpected {field}")


def _validate_manifest(manifest: dict[str, Any], schema: dict[str, Any]) -> None:
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(manifest), key=lambda item: item.json_path)
    if errors:
        first = errors[0]
        raise AnalysisWorkflowError(
            f"Optional verifier manifest failed Schema validation at "
            f"{first.json_path}: {first.message}"
        )
