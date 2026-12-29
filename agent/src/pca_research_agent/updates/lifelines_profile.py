"""Allow-listed isolated verifier profile for lifelines Cox cross-checking."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.updates.models import (
    CandidateProposal,
    VerifierResult,
    VerifierStatus,
    VerifierVisibility,
)
from pca_research_agent.updates.service import (
    ControlledUpdateError,
    ProfileExecution,
)
from pca_research_agent.updates.store import canonical_json_bytes, sha256_file

MAX_INDEX_BYTES = 2 * 1024 * 1024
MAX_WHEEL_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _Command:
    returncode: int
    stdout: bytes
    stderr: bytes


class LifelinesCoxCrosscheckProfile:
    """Evaluate one pinned lifelines wheel as an optional Cox result verifier."""

    profile_id = "python_lifelines_cox_crosscheck_v1"

    def contract_sha256(self, *, project_root: Path) -> str:
        digest = hashlib.sha256()
        digest.update(self.profile_id.encode())
        for path in (
            Path(__file__).resolve(),
            (
                project_root
                / "src"
                / "pca_research_agent"
                / "updates"
                / "verifiers"
                / "lifelines_cox_crosscheck.py"
            ).resolve(),
        ):
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def run(
        self,
        *,
        proposal: CandidateProposal,
        attempt_directory: Path,
        project_root: Path,
        runs_root: Path,
        hidden_input: Path,
        hidden_reference: Path,
    ) -> ProfileExecution:
        self._validate_exact_candidate(proposal)
        attempt_directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        baseline_input, baseline_statistics = self._load_baseline_artifacts(
            proposal,
            runs_root,
        )
        distribution_path, distribution_result = self._download_distribution(
            proposal,
            attempt_directory,
        )
        verifier_results: list[VerifierResult] = [distribution_result]
        package_lock_path = attempt_directory / "environment" / "requirements.lock.txt"
        package_lock_path.parent.mkdir(parents=True, exist_ok=False, mode=0o700)

        with tempfile.TemporaryDirectory(prefix="pca-candidate-lifelines-") as temp_dir:
            environment = Path(temp_dir) / "venv"
            uv = shutil.which("uv")
            if uv is None:
                raise ControlledUpdateError("uv is required for isolated evaluation")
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
            _write_log(attempt_directory / "logs/install.stdout.txt", install.stdout)
            _write_log(attempt_directory / "logs/install.stderr.txt", install.stderr)
            _require_success(install, "candidate installation")

            freeze = _run(
                (uv, "pip", "freeze", "--python", str(candidate_python)),
            )
            _require_success(freeze, "candidate environment freeze")
            _write_private(package_lock_path, freeze.stdout)

            version = _run(
                (
                    str(candidate_python),
                    "-c",
                    "import json, lifelines; print(json.dumps({'version': lifelines.__version__}))",
                )
            )
            _require_success(version, "candidate import")
            version_payload = json.loads(version.stdout)
            version_matches = (
                isinstance(version_payload, dict)
                and version_payload.get("version") == proposal.package_version
            )
            verifier_results.append(
                _result(
                    verifier_id="isolated_import_and_version",
                    visibility=VerifierVisibility.PUBLIC,
                    passed=version_matches,
                    summary=(
                        "Candidate imported in a temporary isolated environment at the pinned version."
                        if version_matches
                        else "Candidate import version did not match the proposal."
                    ),
                    payload={
                        "observed_version": (
                            version_payload.get("version")
                            if isinstance(version_payload, dict)
                            else None
                        ),
                        "expected_version": proposal.package_version,
                        "lock_sha256": sha256_file(package_lock_path),
                    },
                )
            )

            verifier_script = (
                project_root
                / "src"
                / "pca_research_agent"
                / "updates"
                / "verifiers"
                / "lifelines_cox_crosscheck.py"
            )
            public_output = attempt_directory / "public_verifier_output.json"
            public = _run(
                (
                    str(candidate_python),
                    str(verifier_script),
                    "--mode",
                    "public",
                    "--input",
                    str(baseline_input),
                    "--output",
                    str(public_output),
                )
            )
            _write_log(attempt_directory / "logs/public.stdout.txt", public.stdout)
            _write_log(attempt_directory / "logs/public.stderr.txt", public.stderr)
            _require_success(public, "public Cox verifier")
            public_payload = _load_json(public_output)
            reference_payload = _read_statistics_row(baseline_statistics)
            public_passed, public_metrics = self._compare_public(
                public_payload,
                reference_payload,
            )
            verifier_results.append(
                _result(
                    verifier_id="public_tcga_prad_cox_crosscheck",
                    visibility=VerifierVisibility.PUBLIC,
                    passed=public_passed,
                    summary=(
                        "Candidate reproduced the retained R survival estimates within prespecified tolerances."
                        if public_passed
                        else "Candidate disagreed with the retained R survival estimates."
                    ),
                    payload=public_metrics,
                )
            )

            hidden_output = Path(temp_dir) / "hidden_output.json"
            hidden = _run(
                (
                    str(candidate_python),
                    str(verifier_script),
                    "--mode",
                    "hidden",
                    "--input",
                    str(hidden_input),
                    "--output",
                    str(hidden_output),
                )
            )
            _require_success(hidden, "hidden Cox verifier")
            hidden_payload = _load_json(hidden_output)
            expected_hidden = _load_json(hidden_reference)
            hidden_passed, hidden_metrics = _compare_hidden(
                hidden_payload,
                expected_hidden,
            )
            hidden_digest = hashlib.sha256(
                canonical_json_bytes(hidden_payload)
            ).hexdigest()
            verifier_results.append(
                VerifierResult(
                    verifier_id="hidden_synthetic_cox_holdout",
                    visibility=VerifierVisibility.HIDDEN,
                    status=(
                        VerifierStatus.PASS
                        if hidden_passed
                        else VerifierStatus.FAIL
                    ),
                    summary=(
                        "Candidate passed the sealed Cox holdout."
                        if hidden_passed
                        else "Candidate failed the sealed Cox holdout."
                    ),
                    output_sha256=hidden_digest,
                    metrics=hidden_metrics,
                )
            )

        regression = _run(
            ("uv", "run", "pytest", "-q"),
            cwd=project_root,
            timeout_seconds=300,
        )
        regression_payload = {
            "returncode": regression.returncode,
            "stdout_sha256": hashlib.sha256(regression.stdout).hexdigest(),
            "stderr_sha256": hashlib.sha256(regression.stderr).hexdigest(),
            "summary": regression.stdout.decode("utf-8", errors="replace")[-500:],
        }
        _write_log(attempt_directory / "logs/regression.stdout.txt", regression.stdout)
        _write_log(attempt_directory / "logs/regression.stderr.txt", regression.stderr)
        verifier_results.append(
            _result(
                verifier_id="existing_project_regression_suite",
                visibility=VerifierVisibility.REGRESSION,
                passed=regression.returncode == 0,
                summary=(
                    "Existing project regression suite passed."
                    if regression.returncode == 0
                    else "Existing project regression suite failed."
                ),
                payload=regression_payload,
            )
        )
        return ProfileExecution(
            package_lock_path=package_lock_path,
            candidate_distribution_path=distribution_path,
            verifier_results=tuple(verifier_results),
            unresolved_risks=(
                "lifelines is evaluated only as an optional cross-implementation verifier; R survival remains the primary implementation.",
                "PyPI declares an MIT license, but license compatibility still requires human confirmation before production use.",
                "The resolved transitive dependency lock is specific to this evaluation platform.",
                "One retained TCGA-PRAD baseline and one sealed synthetic holdout do not establish universal Cox-model equivalence.",
            ),
        )

    def _compare_public(
        self,
        observed: dict[str, Any],
        reference: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        return _compare_public_absolute_v1(observed, reference)

    def _validate_exact_candidate(self, proposal: CandidateProposal) -> None:
        expected = {
            "package_name": "lifelines",
            "package_version": "0.30.3",
            "distribution_filename": "lifelines-0.30.3-py3-none-any.whl",
            "distribution_sha256": (
                "44802480a28d6cb836c7fea4a54ec0ba220eb31c6d7444589637a8bd66066e8c"
            ),
            "package_index_url": "https://pypi.org/pypi/lifelines/0.30.3/json",
        }
        for field, value in expected.items():
            if getattr(proposal, field) != value:
                raise ControlledUpdateError(
                    f"lifelines verifier profile rejects unexpected {field}"
                )

    def _load_baseline_artifacts(
        self,
        proposal: CandidateProposal,
        runs_root: Path,
    ) -> tuple[Path, Path]:
        resolved: list[Path] = []
        for reference in proposal.baseline_artifacts:
            path = (runs_root / reference.relative_path).resolve()
            try:
                path.relative_to(runs_root)
            except ValueError as error:
                raise ControlledUpdateError(
                    "Baseline Artifact path escapes runs root"
                ) from error
            if sha256_file(path) != reference.sha256:
                raise ControlledUpdateError("Baseline Artifact failed hash validation")
            resolved.append(path)
        inputs = [path for path in resolved if path.name == "patient_survival.csv"]
        statistics = [path for path in resolved if path.name == "statistics.csv"]
        if len(inputs) != 1 or len(statistics) != 1:
            raise ControlledUpdateError(
                "lifelines profile requires exact patient and statistics baselines"
            )
        return inputs[0], statistics[0]

    def _download_distribution(
        self,
        proposal: CandidateProposal,
        attempt_directory: Path,
    ) -> tuple[Path, VerifierResult]:
        with httpx.Client(timeout=30.0, follow_redirects=False) as client:
            response = client.get(proposal.package_index_url)
            response.raise_for_status()
            if len(response.content) > MAX_INDEX_BYTES:
                raise ControlledUpdateError("PyPI metadata response is too large")
            metadata = response.json()
            files = metadata.get("urls") if isinstance(metadata, dict) else None
            if not isinstance(files, list):
                raise ControlledUpdateError("PyPI metadata lacks distribution files")
            matches = [
                item
                for item in files
                if isinstance(item, dict)
                and item.get("filename") == proposal.distribution_filename
                and item.get("packagetype") == "bdist_wheel"
                and item.get("yanked") is False
                and isinstance(item.get("digests"), dict)
                and item["digests"].get("sha256") == proposal.distribution_sha256
            ]
            if len(matches) != 1:
                raise ControlledUpdateError(
                    "Pinned wheel is absent, duplicated, yanked or hash-mismatched"
                )
            distribution_url = str(matches[0].get("url", ""))
            parsed = urlparse(distribution_url)
            if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org":
                raise ControlledUpdateError("Pinned wheel must come from files.pythonhosted.org")
            wheel = client.get(distribution_url)
            wheel.raise_for_status()
            if len(wheel.content) > MAX_WHEEL_BYTES:
                raise ControlledUpdateError("Candidate wheel is too large")
        observed = hashlib.sha256(wheel.content).hexdigest()
        passed = observed == proposal.distribution_sha256
        if not passed:
            raise ControlledUpdateError("Downloaded candidate wheel failed SHA-256")
        path = attempt_directory / "distribution" / proposal.distribution_filename
        _write_private(path, wheel.content)
        return path, _result(
            verifier_id="pypi_distribution_identity",
            visibility=VerifierVisibility.PUBLIC,
            passed=True,
            summary="PyPI metadata and downloaded wheel matched the pinned SHA-256.",
            payload={
                "filename": proposal.distribution_filename,
                "sha256": observed,
                "size_bytes": len(wheel.content),
                "yanked": False,
            },
        )


class LifelinesCoxCrosscheckProfileV2(LifelinesCoxCrosscheckProfile):
    """Use scale-aware public tolerances while retaining the same hidden gate."""

    profile_id = "python_lifelines_cox_crosscheck_v2"

    def _compare_public(
        self,
        observed: dict[str, Any],
        reference: dict[str, Any],
    ) -> tuple[bool, dict[str, Any]]:
        return _compare_public_relative_v2(observed, reference)


def _compare_public_absolute_v1(
    observed: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    exact_pairs = {
        "n_total": ("n_total", "n_total"),
        "events_total": ("events_total", "events_total"),
        "adjusted_n": ("adjusted_n", "adjusted_n"),
        "adjusted_events": ("adjusted_events", "adjusted_events"),
    }
    numeric_pairs = {
        "primary_hazard_ratio": ("primary_hazard_ratio", "primary_hazard_ratio"),
        "primary_ci_low": ("primary_ci_low", "primary_ci_low"),
        "primary_ci_high": ("primary_ci_high", "primary_ci_high"),
        "primary_wald_p": ("primary_wald_p", "primary_wald_p"),
        "adjusted_tp53_hazard_ratio": (
            "adjusted_tp53_hazard_ratio",
            "adjusted_tp53_hazard_ratio",
        ),
        "adjusted_tp53_ci_low": ("adjusted_tp53_ci_low", "adjusted_tp53_ci_low"),
        "adjusted_tp53_ci_high": ("adjusted_tp53_ci_high", "adjusted_tp53_ci_high"),
        "adjusted_tp53_wald_p": (
            "adjusted_tp53_wald_p",
            "adjusted_tp53_wald_p",
        ),
    }
    exact_ok = all(
        int(observed[observed_key]) == int(reference[reference_key])
        for observed_key, reference_key in exact_pairs.values()
    )
    differences = {
        name: abs(float(observed[observed_key]) - float(reference[reference_key]))
        for name, (observed_key, reference_key) in numeric_pairs.items()
    }
    numeric_ok = all(value <= 1e-4 for value in differences.values())
    return exact_ok and numeric_ok, {
        "exact_counts_match": exact_ok,
        "absolute_differences": differences,
        "tolerance": 1e-4,
        "observed_primary_hazard_ratio": observed["primary_hazard_ratio"],
        "reference_primary_hazard_ratio": reference["primary_hazard_ratio"],
        "observed_adjusted_hazard_ratio": observed["adjusted_tp53_hazard_ratio"],
        "reference_adjusted_hazard_ratio": reference["adjusted_tp53_hazard_ratio"],
    }


def _compare_public_relative_v2(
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
        "adjusted_tp53_ci_low": ("adjusted_tp53_ci_low", "adjusted_tp53_ci_low"),
        "adjusted_tp53_ci_high": ("adjusted_tp53_ci_high", "adjusted_tp53_ci_high"),
    }
    p_value_pairs = {
        "primary_wald_p": ("primary_wald_p", "primary_wald_p"),
        "adjusted_tp53_wald_p": (
            "adjusted_tp53_wald_p",
            "adjusted_tp53_wald_p",
        ),
    }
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
    return exact_ok and estimates_ok and p_values_ok, {
        "exact_counts_match": exact_ok,
        "relative_estimate_differences": relative_differences,
        "absolute_p_value_differences": p_value_differences,
        "relative_estimate_tolerance": 1e-4,
        "absolute_p_value_tolerance": 1e-4,
        "observed_primary_hazard_ratio": observed["primary_hazard_ratio"],
        "reference_primary_hazard_ratio": reference["primary_hazard_ratio"],
        "observed_adjusted_hazard_ratio": observed["adjusted_tp53_hazard_ratio"],
        "reference_adjusted_hazard_ratio": reference["adjusted_tp53_hazard_ratio"],
    }


def _compare_hidden(
    observed: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    fields = (
        "n_total",
        "events_total",
        "primary_hazard_ratio",
        "primary_wald_p",
        "adjusted_hazard_ratio",
        "adjusted_wald_p",
    )
    missing = [field for field in fields if field not in observed or field not in reference]
    if missing:
        return False, {"missing_fields": missing}
    counts_ok = (
        int(observed["n_total"]) == int(reference["n_total"])
        and int(observed["events_total"]) == int(reference["events_total"])
    )
    differences = {
        field: abs(float(observed[field]) - float(reference[field]))
        for field in fields[2:]
    }
    numeric_ok = all(value <= 1e-4 for value in differences.values())
    return counts_ok and numeric_ok, {
        "counts_match": counts_ok,
        "absolute_differences": differences,
        "tolerance": 1e-4,
    }


def _read_statistics_row(path: Path) -> dict[str, Any]:
    import csv

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ControlledUpdateError("Reference statistics must contain one row")
    return rows[0]


def _result(
    *,
    verifier_id: str,
    visibility: VerifierVisibility,
    passed: bool,
    summary: str,
    payload: dict[str, Any],
) -> VerifierResult:
    content = canonical_json_bytes(payload)
    return VerifierResult(
        verifier_id=verifier_id,
        visibility=visibility,
        status=VerifierStatus.PASS if passed else VerifierStatus.FAIL,
        summary=summary,
        output_sha256=hashlib.sha256(content).hexdigest(),
        metrics=payload,
    )


def _run(
    argv: tuple[str, ...],
    *,
    cwd: Path | None = None,
    timeout_seconds: int = 180,
) -> _Command:
    completed = subprocess.run(
        argv,
        cwd=cwd,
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
        raise ControlledUpdateError(
            f"{stage} failed with exit code {command.returncode}: {tail}"
        )


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ControlledUpdateError(f"Cannot read verifier JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ControlledUpdateError("Verifier JSON must be an object")
    return payload


def _write_log(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _write_private(path, content)


def _write_private(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_private(path, content)
