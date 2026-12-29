from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from typing import Any, Self

import httpx
import jsonschema

from pca_research_agent.analysis.lifelines_verifier import (
    DISTRIBUTION_FILENAME,
    DISTRIBUTION_SHA256,
)
from pca_research_agent.analysis.lifelines_verifier_v1_1 import (
    EXPECTED_PACKAGE_VERSIONS,
    VENDOR_WHEEL_FILENAME,
    CommandResult,
    IsolatedLifelinesRuntimeV1_1,
    LifelinesCoxVerifierWorkflowV1_1,
    RuntimeExecutionV1_1,
)
from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError
from tests.unit.test_lifelines_optional_verifier import _create_approved_source

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WHEEL_URL = "https://files.pythonhosted.org/packages/example/lifelines-0.30.3-py3-none-any.whl"


class _Response:
    def __init__(
        self,
        *,
        content: bytes = b"{}",
        payload: object | None = None,
        error: httpx.HTTPError | None = None,
    ) -> None:
        self.content = content
        self._payload = payload
        self._error = error

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def json(self) -> object:
        return self._payload


class _Client:
    def __init__(self, responses: dict[str, _Response]) -> None:
        self._responses = responses

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None

    def get(self, url: str) -> _Response:
        response = self._responses[url]
        response.raise_for_status()
        return response


def _metadata(
    *,
    url: str = WHEEL_URL,
    yanked: bool = False,
    sha256: str = DISTRIBUTION_SHA256,
) -> dict[str, Any]:
    return {
        "urls": [
            {
                "filename": DISTRIBUTION_FILENAME,
                "packagetype": "bdist_wheel",
                "yanked": yanked,
                "digests": {"sha256": sha256},
                "url": url,
            }
        ]
    }


class _DownloadedRuntime(IsolatedLifelinesRuntimeV1_1):
    def _download_distribution(self, workspace: Path) -> Path:
        directory = workspace / "distribution"
        directory.mkdir(parents=True)
        path = directory / DISTRIBUTION_FILENAME
        path.write_bytes(b"test-wheel")
        return path


class _RecordingRunner:
    def __init__(
        self,
        *,
        fail_install: bool = False,
        inventory: dict[str, str] | None = None,
    ) -> None:
        self.fail_install = fail_install
        self.inventory = inventory or EXPECTED_PACKAGE_VERSIONS
        self.calls: list[tuple[str, ...]] = []

    def __call__(
        self,
        argv: tuple[str, ...],
        *,
        timeout_seconds: int = 180,
    ) -> CommandResult:
        del timeout_seconds
        self.calls.append(argv)
        if self.fail_install and "install" in argv:
            return CommandResult(1, b"", b"simulated install failure")
        if "list" in argv:
            payload = [
                {"name": name, "version": version} for name, version in self.inventory.items()
            ]
            return CommandResult(0, json.dumps(payload).encode(), b"")
        if "-c" in argv:
            return CommandResult(0, b'{"version":"0.30.3"}\n', b"")
        if "--output" in argv:
            output = Path(argv[argv.index("--output") + 1])
            output.write_text(
                json.dumps(_observed_results()),
                encoding="utf-8",
            )
        return CommandResult(0, b"", b"")


class _FakeRuntimeV1_1:
    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecutionV1_1:
        del input_path, verifier_script
        distribution = workspace / "distribution" / DISTRIBUTION_FILENAME
        lock = workspace / "environment" / "requirements.lock"
        vendor = workspace / "environment" / VENDOR_WHEEL_FILENAME
        inventory = workspace / "environment" / "installed_packages.json"
        output = workspace / "results" / "lifelines_results.json"
        stdout = workspace / "logs" / "verifier.stdout.txt"
        stderr = workspace / "logs" / "verifier.stderr.txt"
        for path in (
            distribution,
            lock,
            vendor,
            inventory,
            output,
            stdout,
            stderr,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
        distribution.write_bytes(b"test-wheel")
        lock.write_text("fully-hashed-test-lock\n", encoding="utf-8")
        vendor.write_bytes(b"test-vendor-wheel")
        inventory.write_text('{"packages":[]}\n', encoding="utf-8")
        output.write_text(json.dumps(_observed_results()), encoding="utf-8")
        stdout.write_text("PASS\n", encoding="utf-8")
        stderr.write_text("", encoding="utf-8")
        return RuntimeExecutionV1_1(
            observed_package_version="0.30.3",
            verified_distribution_sha256=DISTRIBUTION_SHA256,
            distribution_path=distribution,
            dependency_lock_path=lock,
            vendor_wheel_path=vendor,
            environment_inventory_path=inventory,
            output_path=output,
            log_paths=(stdout, stderr),
        )


class _CountingFakeRuntimeV1_1(_FakeRuntimeV1_1):
    def __init__(self) -> None:
        self.calls = 0

    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecutionV1_1:
        self.calls += 1
        return super().execute(
            input_path=input_path,
            verifier_script=verifier_script,
            workspace=workspace,
        )


class _ConcurrentProbeRuntimeV1_1(_FakeRuntimeV1_1):
    def __init__(self) -> None:
        self.calls = 0
        self._guard = Lock()
        self._second_call = Event()

    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecutionV1_1:
        with self._guard:
            self.calls += 1
            call_number = self.calls
            if call_number == 2:
                self._second_call.set()
        if call_number == 1:
            self._second_call.wait(timeout=0.2)
        return super().execute(
            input_path=input_path,
            verifier_script=verifier_script,
            workspace=workspace,
        )


def _observed_results() -> dict[str, float | int]:
    return {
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


class IsolatedLifelinesRuntimeV1_1Tests(unittest.TestCase):
    def _runtime_with_responses(
        self,
        responses: dict[str, _Response],
    ) -> IsolatedLifelinesRuntimeV1_1:
        return IsolatedLifelinesRuntimeV1_1(http_client_factory=lambda: _Client(responses))

    def test_network_error_is_wrapped(self) -> None:
        request = httpx.Request("GET", "https://pypi.org")
        runtime = self._runtime_with_responses(
            {
                "https://pypi.org/pypi/lifelines/0.30.3/json": _Response(
                    error=httpx.ConnectError("offline", request=request)
                )
            }
        )
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            self.assertRaisesRegex(
                AnalysisWorkflowError,
                "distribution download failed",
            ),
        ):
            runtime._download_distribution(Path(temp_dir))

    def test_oversized_index_is_rejected(self) -> None:
        runtime = self._runtime_with_responses(
            {
                "https://pypi.org/pypi/lifelines/0.30.3/json": _Response(
                    content=b"x" * (2 * 1024 * 1024 + 1),
                    payload=_metadata(),
                )
            }
        )
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            self.assertRaisesRegex(
                AnalysisWorkflowError,
                "too large",
            ),
        ):
            runtime._download_distribution(Path(temp_dir))

    def test_yanked_wheel_is_rejected(self) -> None:
        runtime = self._runtime_with_responses(
            {
                "https://pypi.org/pypi/lifelines/0.30.3/json": _Response(
                    payload=_metadata(yanked=True)
                )
            }
        )
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            self.assertRaisesRegex(
                AnalysisWorkflowError,
                "yanked",
            ),
        ):
            runtime._download_distribution(Path(temp_dir))

    def test_wrong_distribution_host_is_rejected(self) -> None:
        runtime = self._runtime_with_responses(
            {
                "https://pypi.org/pypi/lifelines/0.30.3/json": _Response(
                    payload=_metadata(url="https://example.org/lifelines.whl")
                )
            }
        )
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            self.assertRaisesRegex(
                AnalysisWorkflowError,
                "files.pythonhosted.org",
            ),
        ):
            runtime._download_distribution(Path(temp_dir))

    def test_downloaded_wheel_hash_mismatch_is_rejected(self) -> None:
        runtime = self._runtime_with_responses(
            {
                "https://pypi.org/pypi/lifelines/0.30.3/json": _Response(payload=_metadata()),
                WHEEL_URL: _Response(content=b"tampered"),
            }
        )
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            self.assertRaisesRegex(
                AnalysisWorkflowError,
                "SHA-256",
            ),
        ):
            runtime._download_distribution(Path(temp_dir))

    def test_install_failure_is_wrapped(self) -> None:
        runner = _RecordingRunner(fail_install=True)
        runtime = _DownloadedRuntime(
            command_runner=runner,
            uv_locator=lambda _: "/test/uv",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "input.csv"
            script_path = root / "verifier.py"
            workspace = root / "workspace"
            workspace.mkdir()
            input_path.write_text("x\n", encoding="utf-8")
            script_path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "hash-locked dependency installation failed",
            ):
                runtime.execute(
                    input_path=input_path,
                    verifier_script=script_path,
                    workspace=workspace,
                )

    def test_runtime_uses_hashes_no_deps_and_exact_inventory(self) -> None:
        runner = _RecordingRunner()
        runtime = _DownloadedRuntime(
            command_runner=runner,
            uv_locator=lambda _: "/test/uv",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "input.csv"
            script_path = root / "verifier.py"
            workspace = root / "workspace"
            workspace.mkdir()
            input_path.write_text("x\n", encoding="utf-8")
            script_path.write_text("", encoding="utf-8")
            execution = runtime.execute(
                input_path=input_path,
                verifier_script=script_path,
                workspace=workspace,
            )
            install_calls = [call for call in runner.calls if "install" in call]
            self.assertEqual(len(install_calls), 3)
            self.assertIn("--require-hashes", install_calls[0])
            self.assertIn("--only-binary", install_calls[0])
            self.assertTrue(all("--no-deps" in call for call in install_calls))
            inventory = json.loads(execution.environment_inventory_path.read_text(encoding="utf-8"))
            self.assertEqual(len(inventory["packages"]), 23)

    def test_unexpected_environment_package_is_rejected(self) -> None:
        inventory = {**EXPECTED_PACKAGE_VERSIONS, "unapproved": "1.0"}
        runtime = _DownloadedRuntime(
            command_runner=_RecordingRunner(inventory=inventory),
            uv_locator=lambda _: "/test/uv",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "input.csv"
            script_path = root / "verifier.py"
            workspace = root / "workspace"
            workspace.mkdir()
            input_path.write_text("x\n", encoding="utf-8")
            script_path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "inventory does not match",
            ):
                runtime.execute(
                    input_path=input_path,
                    verifier_script=script_path,
                    workspace=workspace,
                )


class LifelinesCoxVerifierWorkflowV1_1Tests(unittest.TestCase):
    def test_concurrent_plan_bound_result_runs_runtime_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id, analysis_id, _ = _create_approved_source(root)
            runtime = _ConcurrentProbeRuntimeV1_1()
            workflow = LifelinesCoxVerifierWorkflowV1_1(runtime=runtime)
            arguments = {
                "task_id": task_id,
                "analysis_id": analysis_id,
                "runs_root": root,
                "verification_id": "verification_3333333333333333",
                "attempt_context": {
                    "attempt_id": "attempt_3333333333333333"
                },
            }

            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(workflow.run, **arguments) for _ in range(2)]
                results = [future.result(timeout=5) for future in futures]

            self.assertEqual(results[0], results[1])
            self.assertEqual(runtime.calls, 1)

    def test_plan_bound_result_replays_without_second_runtime_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id, analysis_id, _ = _create_approved_source(root)
            runtime = _CountingFakeRuntimeV1_1()
            workflow = LifelinesCoxVerifierWorkflowV1_1(runtime=runtime)
            context = {
                "plan_context_version": "3.0.0",
                "attempt_context_id": "dependent_context_1111111111111111",
                "attempt_id": "attempt_1111111111111111",
            }

            first = workflow.run(
                task_id=task_id,
                analysis_id=analysis_id,
                runs_root=root,
                verification_id="verification_1111111111111111",
                attempt_context=context,
            )
            second = workflow.run(
                task_id=task_id,
                analysis_id=analysis_id,
                runs_root=root,
                verification_id="verification_1111111111111111",
                attempt_context=context,
            )

            self.assertEqual(first, second)
            self.assertEqual(runtime.calls, 1)
            snapshots = [
                item
                for item in first["artifacts"]
                if item["artifact_type"] == "dependent_work_node_attempt_context"
            ]
            self.assertEqual(len(snapshots), 1)

    def test_same_result_id_with_different_context_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id, analysis_id, _ = _create_approved_source(root)
            runtime = _CountingFakeRuntimeV1_1()
            workflow = LifelinesCoxVerifierWorkflowV1_1(runtime=runtime)
            workflow.run(
                task_id=task_id,
                analysis_id=analysis_id,
                runs_root=root,
                verification_id="verification_2222222222222222",
                attempt_context={"attempt_id": "attempt_1111111111111111"},
            )

            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "attempt context mismatch",
            ):
                workflow.run(
                    task_id=task_id,
                    analysis_id=analysis_id,
                    runs_root=root,
                    verification_id="verification_2222222222222222",
                    attempt_context={"attempt_id": "attempt_2222222222222222"},
                )
            self.assertEqual(runtime.calls, 1)

    def test_plan_bound_result_rejects_symlinked_index_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id, analysis_id, _ = _create_approved_source(root)
            workflow = LifelinesCoxVerifierWorkflowV1_1(
                runtime=_CountingFakeRuntimeV1_1()
            )
            context = {"attempt_id": "attempt_4444444444444444"}
            manifest = workflow.run(
                task_id=task_id,
                analysis_id=analysis_id,
                runs_root=root,
                verification_id="verification_4444444444444444",
                attempt_context=context,
            )
            context_reference = next(
                item
                for item in manifest["artifacts"]
                if item["artifact_type"]
                == "dependent_work_node_attempt_context"
            )
            context_path = root / context_reference["relative_path"]
            replacement = root / task_id / "same-context-bytes.json"
            replacement.write_bytes(context_path.read_bytes())
            context_path.unlink()
            context_path.symlink_to(replacement)

            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "symlink",
            ):
                workflow.run(
                    task_id=task_id,
                    analysis_id=analysis_id,
                    runs_root=root,
                    verification_id="verification_4444444444444444",
                    attempt_context=context,
                )

    def test_manifest_is_schema_validated_before_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id, analysis_id, _ = _create_approved_source(root)
            manifest = LifelinesCoxVerifierWorkflowV1_1(runtime=_FakeRuntimeV1_1()).run(
                task_id=task_id,
                analysis_id=analysis_id,
                runs_root=root,
            )
            schema = json.loads(
                (
                    PROJECT_ROOT / "schemas" / "optional_cox_verifier_manifest_v1_1.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(manifest, schema)
            self.assertEqual(manifest["capability_version"], "0.1.1")
            self.assertTrue(manifest["runtime_environment"]["dependency_lock_enforced"])

    def test_invalid_manifest_schema_blocks_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id, analysis_id, _ = _create_approved_source(root)
            schema = json.loads(
                (
                    PROJECT_ROOT / "schemas" / "optional_cox_verifier_manifest_v1_1.schema.json"
                ).read_text(encoding="utf-8")
            )
            schema["properties"]["status"] = {"const": "IMPOSSIBLE"}
            schema_path = root / "invalid.schema.json"
            schema_path.write_text(json.dumps(schema), encoding="utf-8")
            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "failed Schema validation",
            ):
                LifelinesCoxVerifierWorkflowV1_1(
                    runtime=_FakeRuntimeV1_1(),
                    manifest_schema_path=schema_path,
                ).run(
                    task_id=task_id,
                    analysis_id=analysis_id,
                    runs_root=root,
                )
            verifier_root = (
                root / task_id / "analyses" / analysis_id / "optional_verifiers" / "lifelines"
            )
            self.assertEqual(list(verifier_root.glob("verification_*")), [])

    def test_dependency_lock_is_fully_hashed(self) -> None:
        lock = PROJECT_ROOT / "workflows" / "lifelines_cox_verifier_v1_1" / "requirements.lock"
        text = lock.read_text(encoding="utf-8")
        package_lines = [
            line for line in text.splitlines() if line and not line.startswith((" ", "#"))
        ]
        self.assertEqual(len(package_lines), 21)
        self.assertNotIn("autograd-gamma==", text)
        lines = text.splitlines()
        for index, line in enumerate(lines):
            if line and not line.startswith((" ", "#")):
                self.assertIn("--hash=sha256:", "\n".join(lines[index : index + 2]))
        self.assertEqual(
            hashlib.sha256(lock.read_bytes()).hexdigest(),
            "e7698ee233aa4178f9680ff9f45e0b780b8f6ee728fa45aa85c76b0f7687e055",
        )


if __name__ == "__main__":
    unittest.main()
