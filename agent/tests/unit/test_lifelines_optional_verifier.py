from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import jsonschema

from pca_research_agent.analysis.lifelines_verifier import (
    DISTRIBUTION_FILENAME,
    DISTRIBUTION_SHA256,
    LifelinesCoxVerifierWorkflow,
    RuntimeExecution,
)
from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FakeRuntime:
    def __init__(self, *, primary_hazard_ratio: float = 2.0) -> None:
        self.primary_hazard_ratio = primary_hazard_ratio

    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecution:
        self.input_path = input_path
        self.verifier_script = verifier_script
        distribution = workspace / "distribution" / DISTRIBUTION_FILENAME
        lock = workspace / "environment" / "requirements.lock.txt"
        output = workspace / "results" / "lifelines_results.json"
        stdout = workspace / "logs" / "lifelines_verifier.stdout.txt"
        stderr = workspace / "logs" / "lifelines_verifier.stderr.txt"
        for path in (distribution, lock, output, stdout, stderr):
            path.parent.mkdir(parents=True, exist_ok=True)
        distribution.write_bytes(b"test-wheel")
        lock.write_text("lifelines==0.30.3\n", encoding="utf-8")
        output.write_text(
            json.dumps(
                {
                    "n_total": 4,
                    "events_total": 2,
                    "primary_hazard_ratio": self.primary_hazard_ratio,
                    "primary_ci_low": 1.1,
                    "primary_ci_high": 3.6,
                    "primary_wald_p": 0.04,
                    "adjusted_n": 4,
                    "adjusted_events": 2,
                    "adjusted_tp53_hazard_ratio": 1.8,
                    "adjusted_tp53_ci_low": 1.0,
                    "adjusted_tp53_ci_high": 3.2,
                    "adjusted_tp53_wald_p": 0.05,
                }
            ),
            encoding="utf-8",
        )
        stdout.write_text("PASS\n", encoding="utf-8")
        stderr.write_text("", encoding="utf-8")
        return RuntimeExecution(
            observed_package_version="0.30.3",
            verified_distribution_sha256=DISTRIBUTION_SHA256,
            distribution_path=distribution,
            package_lock_path=lock,
            output_path=output,
            log_paths=(stdout, stderr),
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reference(path: Path, root: Path, artifact_type: str, media_type: str) -> dict:
    return {
        "artifact_type": artifact_type,
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": _sha256(path),
        "byte_size": path.stat().st_size,
        "media_type": media_type,
    }


def _create_approved_source(root: Path) -> tuple[str, str, Path]:
    task_id = "optional-verifier-test"
    analysis_id = "analysis_0123456789abcdef"
    directory = root / task_id / "analyses" / analysis_id
    input_path = directory / "inputs" / "patient_survival.csv"
    statistics_path = directory / "results" / "statistics.csv"
    input_path.parent.mkdir(parents=True)
    statistics_path.parent.mkdir(parents=True)
    input_path.write_text(
        (
            "pfs_months,pfs_event,tp53_mutant,age,path_t_advanced,"
            "erg_sv_positive\n"
            "10,1,1,60,1,0\n"
            "20,0,1,65,0,0\n"
            "30,1,0,70,1,1\n"
            "40,0,0,75,0,0\n"
        ),
        encoding="utf-8",
    )
    fields = [
        "n_total",
        "events_total",
        "primary_hazard_ratio",
        "primary_ci_low",
        "primary_ci_high",
        "primary_wald_p",
        "adjusted_n",
        "adjusted_events",
        "adjusted_tp53_hazard_ratio",
        "adjusted_tp53_ci_low",
        "adjusted_tp53_ci_high",
        "adjusted_tp53_wald_p",
    ]
    with statistics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "n_total": 4,
                "events_total": 2,
                "primary_hazard_ratio": 2.0,
                "primary_ci_low": 1.1,
                "primary_ci_high": 3.6,
                "primary_wald_p": 0.04,
                "adjusted_n": 4,
                "adjusted_events": 2,
                "adjusted_tp53_hazard_ratio": 1.8,
                "adjusted_tp53_ci_low": 1.0,
                "adjusted_tp53_ci_high": 3.2,
                "adjusted_tp53_wald_p": 0.05,
            }
        )
    stage = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "workflow_id": "pca.survival.tp53_pfs",
        "workflow_version": "0.1.0",
        "seed": 42,
        "artifacts": [
            _reference(
                input_path,
                root,
                "survival_analysis_input_matrix",
                "text/csv",
            ),
            _reference(
                statistics_path,
                root,
                "analysis_statistics",
                "text/csv",
            ),
        ],
    }
    stage_path = directory / "stage_manifest.json"
    stage_path.write_text(
        json.dumps(stage, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    final = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "workflow_id": "pca.survival.tp53_pfs",
        "workflow_version": "0.1.0",
        "status": "APPROVED",
        "stage_manifest_relative_path": stage_path.relative_to(root).as_posix(),
        "stage_manifest_sha256": _sha256(stage_path),
    }
    final_path = directory / "final_manifest.json"
    final_path.write_text(
        json.dumps(final, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    final_index = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "files": [
            _reference(
                final_path,
                root,
                "analysis_final_manifest",
                "application/json",
            )
        ],
    }
    (directory / "final_artifact_index.json").write_text(
        json.dumps(final_index, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return task_id, analysis_id, input_path


class LifelinesOptionalVerifierTests(unittest.TestCase):
    def _run(
        self,
        *,
        root: Path,
        runtime: _FakeRuntime,
    ) -> dict:
        task_id, analysis_id, _ = _create_approved_source(root)
        return LifelinesCoxVerifierWorkflow(runtime=runtime).run(
            task_id=task_id,
            analysis_id=analysis_id,
            runs_root=root,
        )

    def test_matching_cross_implementation_results_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = self._run(root=root, runtime=_FakeRuntime())
            self.assertEqual(manifest["status"], "PASS")
            self.assertTrue(
                manifest["is_optional_cross_implementation_check"]
            )
            self.assertFalse(manifest["can_change_primary_result"])
            self.assertFalse(manifest["can_enter_claim_ledger"])
            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "optional_cox_verifier_manifest.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(manifest, schema)

    def test_numerical_disagreement_is_retained_as_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = self._run(
                root=Path(temp_dir),
                runtime=_FakeRuntime(primary_hazard_ratio=3.0),
            )
            self.assertEqual(manifest["status"], "BLOCKED")
            self.assertFalse(manifest["can_change_primary_result"])

    def test_tampered_source_input_fails_before_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id, analysis_id, input_path = _create_approved_source(root)
            input_path.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "integrity check",
            ):
                LifelinesCoxVerifierWorkflow(runtime=_FakeRuntime()).run(
                    task_id=task_id,
                    analysis_id=analysis_id,
                    runs_root=root,
                )

    def test_default_dependencies_do_not_include_lifelines(self) -> None:
        project = (
            PROJECT_ROOT / "pyproject.toml"
        ).read_text(encoding="utf-8")
        dependency_block = project.split(
            "dependencies = [",
            maxsplit=1,
        )[1].split("]", maxsplit=1)[0]
        self.assertNotIn("lifelines", dependency_block)


if __name__ == "__main__":
    unittest.main()
