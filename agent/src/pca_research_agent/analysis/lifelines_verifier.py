"""Optional, on-demand lifelines cross-check for an approved R Cox analysis."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from pca_research_agent.analysis.cbioportal import canonical_json_bytes
from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.spop_erg import (
    AnalysisWorkflowError,
    _reference_existing,
    _validate_task_id,
    _write_artifact,
    _write_private,
)

CAPABILITY_ID = "pca.survival.cox_lifelines_verifier"
CAPABILITY_VERSION = "0.1.0"
WORKFLOW_ID = CAPABILITY_ID
WORKFLOW_VERSION = CAPABILITY_VERSION
SOURCE_WORKFLOW_ID = "pca.survival.tp53_pfs"
SOURCE_WORKFLOW_VERSION = "0.1.0"
PACKAGE_NAME = "lifelines"
PACKAGE_VERSION = "0.30.3"
DISTRIBUTION_FILENAME = "lifelines-0.30.3-py3-none-any.whl"
DISTRIBUTION_SHA256 = (
    "44802480a28d6cb836c7fea4a54ec0ba220eb31c6d7444589637a8bd66066e8c"
)
PACKAGE_INDEX_URL = "https://pypi.org/pypi/lifelines/0.30.3/json"
APPROVED_CANDIDATE_ID = "candidate_bcd51363ddc17d61"
APPROVED_EVALUATION_SHA256 = (
    "f92d1e1f0c9a148a83a9eb026cf69d4a3c48a1d77bee51fdf693465ab0a34733"
)
APPROVED_REVIEW_SHA256 = (
    "8e47c15fbff12377127f9a21c8e34ab4409b6822088349e1b94462e0737c4659"
)
APPROVED_VERIFIER_PROFILE_SHA256 = (
    "21999b78ae89ee74eeed8868c62255db2c765d08a28822e4eddb285298719551"
)
APPROVED_VERIFIER_SCRIPT_SHA256 = (
    "96715aacd8e1b8de88af4e1849954b8b57b63d7d8b9704911fdf4232b9ad1427"
)
MAX_INDEX_BYTES = 2 * 1024 * 1024
MAX_WHEEL_BYTES = 5 * 1024 * 1024
ANALYSIS_ID_PATTERN = re.compile(r"^analysis_[0-9a-f]{16}$")


@dataclass(frozen=True, slots=True)
class RuntimeExecution:
    """Files produced by one isolated, pinned lifelines execution."""

    observed_package_version: str
    verified_distribution_sha256: str
    distribution_path: Path
    package_lock_path: Path
    output_path: Path
    log_paths: tuple[Path, ...]


class CoxVerifierRuntime(Protocol):
    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecution: ...


@dataclass(frozen=True, slots=True)
class _Command:
    returncode: int
    stdout: bytes
    stderr: bytes


class IsolatedLifelinesRuntime:
    """Download one pinned wheel and run it in a temporary uv environment."""

    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecution:
        distribution_path = self._download_distribution(workspace)
        package_lock_path = workspace / "environment" / "requirements.lock.txt"
        output_path = workspace / "results" / "lifelines_results.json"
        log_directory = workspace / "logs"
        package_lock_path.parent.mkdir(parents=True, exist_ok=False, mode=0o700)
        output_path.parent.mkdir(parents=True, exist_ok=False, mode=0o700)
        log_directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        log_paths: list[Path] = []

        with tempfile.TemporaryDirectory(prefix="pca-lifelines-verifier-") as temp_dir:
            uv = shutil.which("uv")
            if uv is None:
                raise AnalysisWorkflowError(
                    "uv is required for the on-demand lifelines verifier"
                )
            environment = Path(temp_dir) / "venv"
            create = _run((uv, "venv", "--python", sys.executable, str(environment)))
            _require_success(create, "isolated environment creation")
            candidate_python = environment / "bin" / "python"

            install = _run(
                (
                    uv,
                    "pip",
                    "install",
                    "--python",
                    str(candidate_python),
                    str(distribution_path),
                ),
                timeout_seconds=300,
            )
            log_paths.extend(
                _write_command_logs(log_directory, "install", install)
            )
            _require_success(install, "pinned lifelines installation")

            freeze = _run((uv, "pip", "freeze", "--python", str(candidate_python)))
            _require_success(freeze, "candidate environment freeze")
            _write_private(package_lock_path, freeze.stdout)

            version = _run(
                (
                    str(candidate_python),
                    "-c",
                    (
                        "import json, lifelines; "
                        "print(json.dumps({'version': lifelines.__version__}))"
                    ),
                )
            )
            _require_success(version, "lifelines import")
            try:
                version_payload = json.loads(version.stdout)
                observed_version = str(version_payload["version"])
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise AnalysisWorkflowError(
                    "lifelines version command returned invalid JSON"
                ) from error

            verify = _run(
                (
                    str(candidate_python),
                    str(verifier_script),
                    "--mode",
                    "public",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                )
            )
            log_paths.extend(
                _write_command_logs(log_directory, "lifelines_verifier", verify)
            )
            _require_success(verify, "lifelines Cox verification")

        return RuntimeExecution(
            observed_package_version=observed_version,
            verified_distribution_sha256=sha256_file(distribution_path),
            distribution_path=distribution_path,
            package_lock_path=package_lock_path,
            output_path=output_path,
            log_paths=tuple(log_paths),
        )

    def _download_distribution(self, workspace: Path) -> Path:
        with httpx.Client(timeout=30.0, follow_redirects=False) as client:
            response = client.get(PACKAGE_INDEX_URL)
            response.raise_for_status()
            if len(response.content) > MAX_INDEX_BYTES:
                raise AnalysisWorkflowError("PyPI metadata response is too large")
            metadata = response.json()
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
            if (
                parsed.scheme != "https"
                or parsed.hostname != "files.pythonhosted.org"
            ):
                raise AnalysisWorkflowError(
                    "Pinned wheel must come from files.pythonhosted.org"
                )
            wheel = client.get(distribution_url)
            wheel.raise_for_status()
            if len(wheel.content) > MAX_WHEEL_BYTES:
                raise AnalysisWorkflowError("Pinned wheel is too large")
        if hashlib.sha256(wheel.content).hexdigest() != DISTRIBUTION_SHA256:
            raise AnalysisWorkflowError("Downloaded wheel failed pinned SHA-256")
        directory = workspace / "distribution"
        directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        path = directory / DISTRIBUTION_FILENAME
        _write_private(path, wheel.content)
        return path


class LifelinesCoxVerifierWorkflow:
    """Cross-check, but never replace, an approved R survival result."""

    def __init__(
        self,
        *,
        runtime: CoxVerifierRuntime | None = None,
        workflow_root: Path | None = None,
        verifier_script: Path | None = None,
    ) -> None:
        self._runtime = runtime or IsolatedLifelinesRuntime()
        self._workflow_root = (
            workflow_root or locate_default_lifelines_verifier_workflow()
        ).expanduser().resolve()
        self._verifier_script = (
            verifier_script or locate_approved_lifelines_verifier_script()
        ).expanduser().resolve()

    def run(
        self,
        *,
        task_id: str,
        analysis_id: str,
        runs_root: Path,
    ) -> dict[str, Any]:
        _validate_task_id(task_id)
        if not ANALYSIS_ID_PATTERN.fullmatch(analysis_id):
            raise AnalysisWorkflowError("Invalid analysis_id")
        runs_root = runs_root.expanduser().resolve()
        source = _load_approved_source(
            runs_root=runs_root,
            task_id=task_id,
            analysis_id=analysis_id,
        )
        contract = _load_json_object(self._workflow_root / "workflow.json")
        _validate_contract(contract)
        if not self._verifier_script.is_file():
            raise AnalysisWorkflowError("Approved lifelines verifier script is missing")
        if sha256_file(self._verifier_script) != APPROVED_VERIFIER_SCRIPT_SHA256:
            raise AnalysisWorkflowError(
                "lifelines verifier script does not match the approved SHA-256"
            )

        created_at = datetime.now(UTC).isoformat()
        verification_id = "verification_" + hashlib.sha256(
            (
                f"{task_id}|{analysis_id}|{CAPABILITY_ID}|"
                f"{CAPABILITY_VERSION}|{created_at}"
            ).encode()
        ).hexdigest()[:16]
        analysis_directory = runs_root / task_id / "analyses" / analysis_id
        target = (
            analysis_directory
            / "optional_verifiers"
            / "lifelines"
            / verification_id
        )
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(tempfile.mkdtemp(prefix=f".{verification_id}.", dir=target.parent))
        os.chmod(staging, 0o700)
        relative_prefix = target.relative_to(runs_root)

        try:
            artifacts = []
            artifacts.append(
                _write_artifact(
                    staging=staging,
                    relative_prefix=relative_prefix,
                    relative_within_bundle=Path("workflow") / "workflow.json",
                    content=canonical_json_bytes(contract),
                    artifact_type="optional_verifier_workflow_contract",
                    media_type="application/json",
                )
            )
            script_reference = _write_artifact(
                staging=staging,
                relative_prefix=relative_prefix,
                relative_within_bundle=Path("code") / "lifelines_cox_crosscheck.py",
                content=self._verifier_script.read_bytes(),
                artifact_type="optional_verifier_code_snapshot",
                media_type="text/x-python",
            )
            artifacts.append(script_reference)
            execution = self._runtime.execute(
                input_path=source["input_path"],
                verifier_script=staging / "code" / "lifelines_cox_crosscheck.py",
                workspace=staging,
            )
            if execution.observed_package_version != PACKAGE_VERSION:
                raise AnalysisWorkflowError(
                    "Installed lifelines version does not match the approved version"
                )
            if (
                execution.verified_distribution_sha256
                != DISTRIBUTION_SHA256
            ):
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
                    execution.package_lock_path,
                    "candidate_environment_lock",
                    "text/plain",
                ),
                (
                    execution.output_path,
                    "optional_cox_verifier_output",
                    "application/json",
                ),
                *(
                    (path, "command_log", "text/plain")
                    for path in execution.log_paths
                ),
            )
            for path, artifact_type, media_type in artifact_specs:
                if not path.is_file():
                    raise AnalysisWorkflowError(
                        f"Optional verifier output is missing: {path.name}"
                    )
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
                "schema_version": "1.0.0",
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
                    "verifier_profile_sha256": (
                        APPROVED_VERIFIER_PROFILE_SHA256
                    ),
                    "verifier_script_sha256": (
                        APPROVED_VERIFIER_SCRIPT_SHA256
                    ),
                },
                "runtime_environment": {
                    "python_version": platform.python_version(),
                    "python_implementation": platform.python_implementation(),
                    "package_name": PACKAGE_NAME,
                    "package_version": execution.observed_package_version,
                    "distribution_filename": DISTRIBUTION_FILENAME,
                    "distribution_sha256": DISTRIBUTION_SHA256,
                    "distribution_mode": "ON_DEMAND",
                },
                "comparison": comparison,
                "observed_results": observed,
                "artifacts": [item.to_dict() for item in artifacts],
                "is_optional_cross_implementation_check": True,
                "can_change_primary_result": False,
                "can_enter_claim_ledger": False,
            }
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
                        "schema_version": "1.0.0",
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
            if staging.exists():
                shutil.rmtree(staging)
            raise


def locate_default_lifelines_verifier_workflow() -> Path:
    relative = Path("workflows") / "lifelines_cox_verifier_v1"
    return _locate_project_file(relative / "workflow.json").parent


def locate_approved_lifelines_verifier_script() -> Path:
    relative = (
        Path("src")
        / "pca_research_agent"
        / "updates"
        / "verifiers"
        / "lifelines_cox_crosscheck.py"
    )
    return _locate_project_file(relative)


def _locate_project_file(relative: Path) -> Path:
    candidates = [Path.cwd() / relative]
    module_path = Path(__file__).resolve()
    candidates.extend(parent / relative for parent in module_path.parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AnalysisWorkflowError(f"Could not locate {relative}")


def _load_approved_source(
    *,
    runs_root: Path,
    task_id: str,
    analysis_id: str,
) -> dict[str, Any]:
    directory = (runs_root / task_id / "analyses" / analysis_id).resolve()
    _require_within(directory, runs_root)
    final_path = directory / "final_manifest.json"
    final_index = _load_json_object(directory / "final_artifact_index.json")
    final = _load_json_object(final_path)
    final_reference = _indexed_reference(
        final_index,
        artifact_type="analysis_final_manifest",
        path=final_path,
        runs_root=runs_root,
    )
    if final.get("status") != "APPROVED":
        raise AnalysisWorkflowError(
            "Optional verifier requires an APPROVED primary analysis"
        )
    if (
        final.get("task_id") != task_id
        or final.get("analysis_id") != analysis_id
        or final.get("workflow_id") != SOURCE_WORKFLOW_ID
        or final.get("workflow_version") != SOURCE_WORKFLOW_VERSION
    ):
        raise AnalysisWorkflowError("Primary analysis identity is not supported")

    stage_path = (
        runs_root / str(final.get("stage_manifest_relative_path", ""))
    ).resolve()
    _require_within(stage_path, runs_root)
    expected_stage_sha = str(final.get("stage_manifest_sha256", ""))
    if sha256_file(stage_path) != expected_stage_sha:
        raise AnalysisWorkflowError("Primary stage manifest failed integrity check")
    stage = _load_json_object(stage_path)
    if (
        stage.get("task_id") != task_id
        or stage.get("analysis_id") != analysis_id
        or stage.get("workflow_id") != SOURCE_WORKFLOW_ID
        or stage.get("workflow_version") != SOURCE_WORKFLOW_VERSION
        or stage.get("seed") != 42
    ):
        raise AnalysisWorkflowError("Primary stage identity is not supported")
    stage_reference = _plain_reference(stage_path, runs_root)
    input_reference, input_path = _stage_artifact(
        stage,
        artifact_type="survival_analysis_input_matrix",
        runs_root=runs_root,
    )
    statistics_reference, statistics_path = _stage_artifact(
        stage,
        artifact_type="analysis_statistics",
        runs_root=runs_root,
    )
    return {
        "final_reference": final_reference,
        "stage_reference": stage_reference,
        "input_reference": input_reference,
        "statistics_reference": statistics_reference,
        "input_path": input_path,
        "statistics_path": statistics_path,
    }


def _indexed_reference(
    index: dict[str, Any],
    *,
    artifact_type: str,
    path: Path,
    runs_root: Path,
) -> dict[str, Any]:
    files = index.get("files")
    if not isinstance(files, list):
        raise AnalysisWorkflowError("Artifact index lacks files")
    matches = [
        item
        for item in files
        if isinstance(item, dict) and item.get("artifact_type") == artifact_type
    ]
    if len(matches) != 1:
        raise AnalysisWorkflowError(
            f"Artifact index requires one {artifact_type}"
        )
    reference = dict(matches[0])
    resolved = (runs_root / str(reference.get("relative_path", ""))).resolve()
    _require_within(resolved, runs_root)
    if resolved != path or sha256_file(path) != reference.get("sha256"):
        raise AnalysisWorkflowError(f"{artifact_type} failed integrity check")
    if path.stat().st_size != reference.get("byte_size"):
        raise AnalysisWorkflowError(f"{artifact_type} byte size changed")
    return reference


def _stage_artifact(
    stage: dict[str, Any],
    *,
    artifact_type: str,
    runs_root: Path,
) -> tuple[dict[str, Any], Path]:
    artifacts = stage.get("artifacts")
    if not isinstance(artifacts, list):
        raise AnalysisWorkflowError("Stage manifest lacks artifacts")
    matches = [
        item
        for item in artifacts
        if isinstance(item, dict) and item.get("artifact_type") == artifact_type
    ]
    if len(matches) != 1:
        raise AnalysisWorkflowError(
            f"Stage manifest requires one {artifact_type}"
        )
    reference = dict(matches[0])
    path = (runs_root / str(reference.get("relative_path", ""))).resolve()
    _require_within(path, runs_root)
    if sha256_file(path) != reference.get("sha256"):
        raise AnalysisWorkflowError(f"{artifact_type} failed integrity check")
    if path.stat().st_size != reference.get("byte_size"):
        raise AnalysisWorkflowError(f"{artifact_type} byte size changed")
    return reference, path


def _plain_reference(path: Path, runs_root: Path) -> dict[str, Any]:
    return {
        "artifact_type": "analysis_stage_manifest",
        "relative_path": path.relative_to(runs_root).as_posix(),
        "sha256": sha256_file(path),
        "byte_size": path.stat().st_size,
        "media_type": "application/json",
    }


def _compare_public(
    observed: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    exact_pairs = {
        "n_total": ("n_total", "n_total"),
        "events_total": ("events_total", "events_total"),
        "adjusted_n": ("adjusted_n", "adjusted_n"),
        "adjusted_events": ("adjusted_events", "adjusted_events"),
    }
    estimate_pairs = {
        "primary_hazard_ratio": ("primary_hazard_ratio", "primary_hazard_ratio"),
        "primary_ci_low": ("primary_ci_low", "primary_ci_low"),
        "primary_ci_high": ("primary_ci_high", "primary_ci_high"),
        "adjusted_tp53_hazard_ratio": (
            "adjusted_tp53_hazard_ratio",
            "adjusted_tp53_hazard_ratio",
        ),
        "adjusted_tp53_ci_low": (
            "adjusted_tp53_ci_low",
            "adjusted_tp53_ci_low",
        ),
        "adjusted_tp53_ci_high": (
            "adjusted_tp53_ci_high",
            "adjusted_tp53_ci_high",
        ),
    }
    p_value_pairs = {
        "primary_wald_p": ("primary_wald_p", "primary_wald_p"),
        "adjusted_tp53_wald_p": (
            "adjusted_tp53_wald_p",
            "adjusted_tp53_wald_p",
        ),
    }
    required = {
        key
        for pair in (*exact_pairs.values(), *estimate_pairs.values(), *p_value_pairs.values())
        for key in pair
    }
    missing = sorted(required - set(observed) | required - set(reference))
    if missing:
        raise AnalysisWorkflowError(
            f"Cox comparison is missing required fields: {missing}"
        )
    exact_ok = all(
        int(observed[observed_key]) == int(reference[reference_key])
        for observed_key, reference_key in exact_pairs.values()
    )
    relative_differences = {
        name: abs(float(observed[observed_key]) - float(reference[reference_key]))
        / max(abs(float(reference[reference_key])), 1e-12)
        for name, (observed_key, reference_key) in estimate_pairs.items()
    }
    p_value_differences = {
        name: abs(float(observed[observed_key]) - float(reference[reference_key]))
        for name, (observed_key, reference_key) in p_value_pairs.items()
    }
    estimates_ok = all(value <= 1e-4 for value in relative_differences.values())
    p_values_ok = all(value <= 1e-4 for value in p_value_differences.values())
    passed = exact_ok and estimates_ok and p_values_ok
    return passed, {
        "exact_counts_match": exact_ok,
        "relative_estimate_differences": relative_differences,
        "absolute_p_value_differences": p_value_differences,
        "relative_estimate_tolerance": 1e-4,
        "absolute_p_value_tolerance": 1e-4,
        "observed_primary_hazard_ratio": observed["primary_hazard_ratio"],
        "reference_primary_hazard_ratio": reference["primary_hazard_ratio"],
        "observed_adjusted_hazard_ratio": observed[
            "adjusted_tp53_hazard_ratio"
        ],
        "reference_adjusted_hazard_ratio": reference[
            "adjusted_tp53_hazard_ratio"
        ],
    }


def _read_statistics_row(path: Path) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise AnalysisWorkflowError("Reference statistics must contain one row")
    return rows[0]


def _validate_contract(contract: dict[str, Any]) -> None:
    expected = {
        "schema_version": "1.0.0",
        "workflow_id": WORKFLOW_ID,
        "version": WORKFLOW_VERSION,
        "maturity": "EXPERIMENTAL",
        "distribution_mode": "ON_DEMAND",
        "primary_implementation": "R survival",
    }
    for field, value in expected.items():
        if contract.get(field) != value:
            raise AnalysisWorkflowError(
                f"Optional verifier contract has unexpected {field}"
            )


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisWorkflowError(f"Cannot read JSON Artifact: {path}") from error
    if not isinstance(payload, dict):
        raise AnalysisWorkflowError(f"JSON Artifact must be an object: {path}")
    return payload


def _require_within(path: Path, root: Path) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise AnalysisWorkflowError("Artifact path escapes runs root") from error
    if not path.is_file() and path.suffix:
        raise AnalysisWorkflowError(f"Required Artifact does not exist: {path}")


def _run(
    argv: tuple[str, ...],
    *,
    timeout_seconds: int = 180,
) -> _Command:
    completed = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        timeout=timeout_seconds,
    )
    return _Command(
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )


def _require_success(command: _Command, stage: str) -> None:
    if command.returncode != 0:
        tail = command.stderr.decode("utf-8", errors="replace")[-1000:]
        raise AnalysisWorkflowError(
            f"{stage} failed with exit code {command.returncode}: {tail}"
        )


def _write_command_logs(
    directory: Path,
    stem: str,
    command: _Command,
) -> tuple[Path, Path]:
    stdout_path = directory / f"{stem}.stdout.txt"
    stderr_path = directory / f"{stem}.stderr.txt"
    _write_private(stdout_path, command.stdout)
    _write_private(stderr_path, command.stderr)
    return stdout_path, stderr_path


def _verify_output_bundle(*, target: Path, runs_root: Path) -> None:
    try:
        target_relative = target.relative_to(runs_root)
        cursor = runs_root
        for component in target_relative.parts:
            cursor = cursor / component
            metadata = cursor.lstat()
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(
                metadata.st_mode
            ):
                raise AnalysisWorkflowError(
                    "Optional verifier bundle path is untrusted"
                )
        index_path = target / "artifact_index.json"
        index_metadata = index_path.lstat()
    except (OSError, ValueError) as error:
        raise AnalysisWorkflowError(
            "Optional verifier bundle path is untrusted"
        ) from error
    if stat.S_ISLNK(index_metadata.st_mode) or not stat.S_ISREG(
        index_metadata.st_mode
    ):
        raise AnalysisWorkflowError("Optional verifier index is untrusted")
    index = _load_json_object(index_path)
    files = index.get("files")
    if not isinstance(files, list) or not files:
        raise AnalysisWorkflowError("Optional verifier index lacks files")
    for item in files:
        if not isinstance(item, dict):
            raise AnalysisWorkflowError("Optional verifier index entry is invalid")
        relative = Path(str(item.get("relative_path", "")))
        if not relative.parts or relative.is_absolute() or any(
            part in {"", ".", ".."} for part in relative.parts
        ):
            raise AnalysisWorkflowError("Optional verifier Artifact path is invalid")
        path = runs_root
        try:
            for component in relative.parts:
                path = path / component
                metadata = path.lstat()
                if stat.S_ISLNK(metadata.st_mode):
                    raise AnalysisWorkflowError(
                        "Optional verifier Artifact path contains a symlink"
                    )
        except OSError as error:
            raise AnalysisWorkflowError(
                "Optional verifier Artifact is missing"
            ) from error
        if not stat.S_ISREG(metadata.st_mode):
            raise AnalysisWorkflowError("Optional verifier Artifact is not a file")
        if sha256_file(path) != item.get("sha256"):
            raise AnalysisWorkflowError("Optional verifier Artifact hash mismatch")
        if path.stat().st_size != item.get("byte_size"):
            raise AnalysisWorkflowError("Optional verifier Artifact size mismatch")
