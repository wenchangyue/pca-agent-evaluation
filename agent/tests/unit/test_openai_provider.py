from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from jsonschema import Draft202012Validator, FormatChecker
from openai import OpenAI

from pca_research_agent import cli
from pca_research_agent.decomposition.intent import StructuredResearchIntentExtractor
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIProviderConfig,
    OpenAIProviderConfigurationError,
    OpenAIResearchIntentClient,
    ProviderCallStore,
    ProviderCallStoreError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT_ROOT / "schemas"


def _unresolved() -> dict[str, object]:
    return {"values": [], "status": "UNRESOLVED", "evidence": []}


def _intent_candidate() -> dict[str, object]:
    context = {
        field: _unresolved()
        for field in (
            "disease",
            "disease_stage",
            "subtype",
            "specimen_site",
            "treatment_context",
            "species_model",
            "comparator",
            "clinical_endpoint",
            "time_origin",
            "analysis_unit",
            "data_modality",
            "biological_compartment",
        )
    }
    context["disease"] = {
        "values": ["prostate_cancer"],
        "status": "EXPLICIT",
        "evidence": ["前列腺癌"],
    }
    context["clinical_endpoint"] = {
        "values": ["PFS"],
        "status": "EXPLICIT",
        "evidence": ["PFS"],
    }
    return {
        "language": "zh",
        "confidence": 0.94,
        "subjects": [
            {
                "input_name": "TP53",
                "subject_type": "gene_or_protein",
                "normalized_name": "TP53",
                "identity_status": "UNVERIFIED",
            }
        ],
        "question_types": ["prognosis", "analysis"],
        "context": context,
        "desired_outputs": ["analysis_results", "research_report"],
        "constraints": [],
        "critical_ambiguities": [],
        "notes": [],
    }


class _FakeUsage:
    def to_dict(self) -> dict[str, object]:
        return {
            "input_tokens": 321,
            "input_tokens_details": {
                "cached_tokens": 100,
                "cache_write_tokens": 20,
            },
            "output_tokens": 123,
            "output_tokens_details": {"reasoning_tokens": 50},
            "total_tokens": 444,
        }


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.id = "resp_test_123"
        self.model = "gpt-5.6-sol"
        self.status = "completed"
        self.error = None
        self.output_text = json.dumps(payload, ensure_ascii=False)
        self.usage = _FakeUsage()
        self._request_id = "req_test_123"

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "model": self.model,
            "status": self.status,
            "error": self.error,
            "output_text": self.output_text,
            "usage": self.usage.to_dict(),
        }


class _FakeResponses:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(dict(kwargs))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class _FakeOpenAIClient:
    def __init__(self, response: object) -> None:
        self.responses = _FakeResponses(response)


class _FakeSDKError(RuntimeError):
    status_code = 429
    request_id = "req_failure_123"


def _assert_omitted_schema_keywords(test: unittest.TestCase, value: object) -> None:
    forbidden = {
        "$schema",
        "$id",
        "minLength",
        "minimum",
        "minItems",
        "allOf",
        "if",
        "then",
        "else",
    }
    if isinstance(value, dict):
        test.assertFalse(forbidden & set(value))
        for child in value.values():
            _assert_omitted_schema_keywords(test, child)
    elif isinstance(value, list):
        for child in value:
            _assert_omitted_schema_keywords(test, child)


class OpenAIProviderTests(unittest.TestCase):
    def test_provider_and_decomposition_exports_support_either_import_order(self) -> None:
        import_orders = (
            (
                "provider_first",
                (
                    "from pca_research_agent.providers import OpenAIProviderConfig; "
                    "from pca_research_agent.decomposition import "
                    "TaskDecompositionBundleStore; "
                    "assert OpenAIProviderConfig and TaskDecompositionBundleStore"
                ),
            ),
            (
                "decomposition_first",
                (
                    "from pca_research_agent.decomposition import ScientificDecomposer; "
                    "from pca_research_agent.providers import ProviderCallBundle; "
                    "assert ScientificDecomposer and ProviderCallBundle"
                ),
            ),
        )
        for name, program in import_orders:
            with self.subTest(import_order=name):
                completed = subprocess.run(
                    [sys.executable, "-c", program],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_config_rejects_unknown_reasoning_effort_and_retry_excess(self) -> None:
        with self.assertRaises(OpenAIProviderConfigurationError):
            OpenAIProviderConfig(reasoning_effort="extreme")
        with self.assertRaises(OpenAIProviderConfigurationError):
            OpenAIProviderConfig(max_retries=6)

    def test_invalid_call_id_fails_before_provider_call_or_artifact_write(self) -> None:
        fake = _FakeOpenAIClient(_FakeResponse(_intent_candidate()))
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            client = OpenAIResearchIntentClient(
                task_id="provider-invalid-call-id",
                runs_root=runs_root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "invalid_call_id",
            )
            with self.assertRaisesRegex(
                OpenAIProviderConfigurationError,
                "provider_call_ prefix",
            ):
                client.extract_research_intent({"raw_text": "TP53"})
            self.assertEqual(fake.responses.calls, [])
            self.assertFalse(runs_root.exists())

    def test_success_uses_strict_responses_contract_and_persists_receipt(self) -> None:
        fake = _FakeOpenAIClient(_FakeResponse(_intent_candidate()))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIResearchIntentClient(
                task_id="provider-test-success",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_success",
            )
            request = DispatchRequest(raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。")
            dispatch = Dispatcher().dispatch(request)
            intent = StructuredResearchIntentExtractor(client).extract(
                request,
                request.raw_text,
                dispatch,
            )

            self.assertEqual(intent.subjects[0].normalized_name, "TP53")
            self.assertEqual(intent.context.clinical_endpoint.values, ("PFS",))
            self.assertEqual(len(fake.responses.calls), 1)
            api_request = fake.responses.calls[0]
            self.assertEqual(api_request["model"], "gpt-5.6-sol")
            self.assertEqual(api_request["reasoning"], {"effort": "medium"})
            self.assertFalse(api_request["store"])
            self.assertEqual(api_request["truncation"], "disabled")
            output_format = api_request["text"]["format"]  # type: ignore[index]
            self.assertTrue(output_format["strict"])
            self.assertEqual(output_format["type"], "json_schema")
            _assert_omitted_schema_keywords(self, output_format["schema"])
            self.assertEqual(
                output_format["schema"]["properties"]["language"]["type"],  # type: ignore[index]
                "string",
            )
            self.assertEqual(
                output_format["schema"]["$defs"]["contextValue"]["properties"][  # type: ignore[index]
                    "status"
                ]["type"],
                "string",
            )
            self.assertFalse(
                output_format["schema"]["additionalProperties"]  # type: ignore[index]
            )

            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.status, "SUCCESS")
            self.assertEqual(receipt.request_id, "req_test_123")
            self.assertEqual(receipt.usage["total_tokens"], 444)
            self.assertEqual(receipt.usage["cached_input_tokens"], 100)
            self.assertEqual(receipt.usage["cache_write_input_tokens"], 20)
            bundle = (
                Path(temp_dir)
                / "provider-test-success"
                / "provider_calls"
                / "provider_call_success"
            )
            receipt_payload = json.loads((bundle / "receipt.json").read_text())
            request_payload = json.loads((bundle / "request.json").read_text())
            self.assertEqual(
                request_payload["input_payload"],
                {
                    "raw_text": request.raw_text,
                    "normalized_text": request.raw_text,
                    "input_mode": request.input_mode.value,
                    "task_mode": dispatch.request_kind.value,
                    "default_disease": "prostate_cancer",
                    "rules": {
                        "unknown_is_not_false": True,
                        "do_not_answer_question": True,
                        "preserve_disease_stage_and_endpoint_distinctions": True,
                        "required_execution_constraints": [],
                    },
                },
            )
            receipt_schema = json.loads(
                (SCHEMA_ROOT / "provider_call_receipt.schema.json").read_text()
            )
            Draft202012Validator(
                receipt_schema,
                format_checker=FormatChecker(),
            ).validate(receipt_payload)
            for name, reference_key in (
                ("request.json", "request_artifact"),
                ("response.json", "outcome_artifact"),
            ):
                content = (bundle / name).read_bytes()
                self.assertEqual(
                    hashlib.sha256(content).hexdigest(),
                    receipt_payload[reference_key]["sha256"],
                )
                mode = stat.S_IMODE((bundle / name).stat().st_mode)
                self.assertEqual(mode, 0o600)
            self.assertEqual(stat.S_IMODE((bundle / "receipt.json").stat().st_mode), 0o600)

            loaded = ProviderCallStore(
                Path(temp_dir),
                schema_root=SCHEMA_ROOT,
            ).load(
                task_id="provider-test-success",
                call_id="provider_call_success",
            )
            self.assertEqual(loaded.receipt, receipt)
            self.assertEqual(
                loaded.outcome["parsed_output"]["subjects"][0]["normalized_name"],  # type: ignore[index]
                "TP53",
            )
            self.assertEqual(
                loaded.receipt_artifact["relative_path"],
                "provider-test-success/provider_calls/"
                "provider_call_success/receipt.json",
            )

            (bundle / "request.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ProviderCallStoreError,
                "identity|reference",
            ):
                ProviderCallStore(
                    Path(temp_dir),
                    schema_root=SCHEMA_ROOT,
                ).load(
                    task_id="provider-test-success",
                    call_id="provider_call_success",
                )

    def test_official_sdk_serializes_responses_request_without_network(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(
                200,
                headers={"x-request-id": "req_sdk_mock"},
                json={
                    "id": "resp_sdk_mock",
                    "object": "response",
                    "created_at": 1_786_000_000,
                    "status": "completed",
                    "completed_at": 1_786_000_001,
                    "error": None,
                    "incomplete_details": None,
                    "instructions": None,
                    "max_output_tokens": 8192,
                    "model": "gpt-5.6-sol",
                    "output": [
                        {
                            "id": "msg_sdk_mock",
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(
                                        _intent_candidate(),
                                        ensure_ascii=False,
                                    ),
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                    "parallel_tool_calls": True,
                    "previous_response_id": None,
                    "reasoning": {"effort": "medium", "summary": None},
                    "store": False,
                    "temperature": None,
                    "text": {"format": {"type": "text"}},
                    "tool_choice": "auto",
                    "tools": [],
                    "top_p": None,
                    "truncation": "disabled",
                    "usage": {
                        "input_tokens": 200,
                        "input_tokens_details": {
                            "cached_tokens": 20,
                            "cache_write_tokens": 0,
                        },
                        "output_tokens": 80,
                        "output_tokens_details": {"reasoning_tokens": 30},
                        "total_tokens": 280,
                    },
                },
            )

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        sdk_client = OpenAI(
            api_key="test-only-not-a-real-key",
            max_retries=0,
            http_client=http_client,
        )
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                client = OpenAIResearchIntentClient(
                    task_id="provider-sdk-mock",
                    runs_root=Path(temp_dir),
                    client=sdk_client,
                    schema_root=SCHEMA_ROOT,
                    call_id_factory=lambda: "provider_call_sdk_mock",
                )
                output = client.extract_research_intent({"raw_text": "TP53 and PFS"})
                self.assertEqual(output["subjects"][0]["normalized_name"], "TP53")
                self.assertEqual(captured["model"], "gpt-5.6-sol")
                self.assertEqual(captured["reasoning"], {"effort": "medium"})
                self.assertFalse(captured["store"])
                self.assertEqual(captured["text"]["format"]["type"], "json_schema")  # type: ignore[index]
                self.assertTrue(captured["text"]["format"]["strict"])  # type: ignore[index]
                receipt = client.last_receipt
                self.assertIsNotNone(receipt)
                assert receipt is not None
                self.assertEqual(receipt.request_id, "req_sdk_mock")
                self.assertEqual(receipt.usage["total_tokens"], 280)
        finally:
            sdk_client.close()

    def test_provider_failure_is_redacted_and_persisted(self) -> None:
        fake = _FakeOpenAIClient(_FakeSDKError("rate limited with sk-secret123456789"))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIResearchIntentClient(
                task_id="provider-test-failure",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_failure",
            )
            with self.assertRaises(OpenAIProviderCallError) as caught:
                client.extract_research_intent({"raw_text": "TP53"})
            self.assertEqual(caught.exception.call_id, "provider_call_failure")
            self.assertEqual(
                caught.exception.receipt_path,
                "provider-test-failure/provider_calls/provider_call_failure/receipt.json",
            )
            bundle = (
                Path(temp_dir)
                / "provider-test-failure"
                / "provider_calls"
                / "provider_call_failure"
            )
            receipt = json.loads((bundle / "receipt.json").read_text())
            response = json.loads((bundle / "response.json").read_text())
            self.assertEqual(receipt["status"], "FAILED")
            self.assertEqual(receipt["request_id"], "req_failure_123")
            self.assertEqual(receipt["error"]["status_code"], 429)
            self.assertNotIn("sk-secret", json.dumps(response))
            self.assertIn("[REDACTED]", response["error"]["message"])
            loaded = ProviderCallStore(
                Path(temp_dir),
                schema_root=SCHEMA_ROOT,
            ).load(
                task_id="provider-test-failure",
                call_id="provider_call_failure",
            )
            self.assertEqual(loaded.receipt.status, "FAILED")
            self.assertEqual(loaded.outcome["error"], loaded.receipt.error)

    def test_post_publish_verification_failure_removes_unverified_bundle(self) -> None:
        fake = _FakeOpenAIClient(_FakeResponse(_intent_candidate()))
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir)
            client = OpenAIResearchIntentClient(
                task_id="provider-verification-cleanup",
                runs_root=runs_root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_verification_cleanup",
            )
            with (
                patch.object(
                    ProviderCallStore,
                    "_verify_bundle",
                    side_effect=ProviderCallStoreError("forced verification failure"),
                ),
                self.assertRaises(OpenAIProviderCallError),
            ):
                client.extract_research_intent({"raw_text": "TP53"})
            target = (
                runs_root
                / "provider-verification-cleanup"
                / "provider_calls"
                / "provider_call_verification_cleanup"
            )
            self.assertFalse(target.exists())

    def test_empty_provider_error_message_still_persists_failed_receipt(self) -> None:
        fake = _FakeOpenAIClient(RuntimeError())
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIResearchIntentClient(
                task_id="provider-test-empty-error",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_empty_error",
            )
            with self.assertRaises(OpenAIProviderCallError) as caught:
                client.extract_research_intent({"raw_text": "TP53"})
            self.assertEqual(
                caught.exception.receipt_path,
                "provider-test-empty-error/provider_calls/"
                "provider_call_empty_error/receipt.json",
            )
            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.status, "FAILED")
            self.assertEqual(
                receipt.error["message"],  # type: ignore[index]
                "Provider call failed without a public error message",
            )

    def test_semantically_invalid_context_fails_before_success_receipt(self) -> None:
        invalid = _intent_candidate()
        invalid["context"]["disease_stage"] = {  # type: ignore[index]
            "values": ["mCRPC"],
            "status": "UNRESOLVED",
            "evidence": [],
        }
        fake = _FakeOpenAIClient(_FakeResponse(invalid))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIResearchIntentClient(
                task_id="provider-test-invalid",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_invalid",
            )
            with self.assertRaises(OpenAIProviderCallError):
                client.extract_research_intent({"raw_text": "TP53"})
            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.status, "FAILED")
            self.assertEqual(receipt.error["error_type"], "ValueError")  # type: ignore[index]

    def test_symlinked_task_parent_fails_closed_without_external_write(self) -> None:
        fake = _FakeOpenAIClient(_FakeResponse(_intent_candidate()))
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            tempfile.TemporaryDirectory() as external_dir,
        ):
            runs_root = Path(temp_dir)
            (runs_root / "provider-symlink-task").symlink_to(
                Path(external_dir),
                target_is_directory=True,
            )
            client = OpenAIResearchIntentClient(
                task_id="provider-symlink-task",
                runs_root=runs_root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_symlink",
            )
            with self.assertRaises(OpenAIProviderCallError) as caught:
                client.extract_research_intent({"raw_text": "TP53"})
            self.assertIsNone(caught.exception.receipt_path)
            self.assertEqual(list(Path(external_dir).iterdir()), [])

    def test_openai_cli_requires_task_id_without_calling_provider(self) -> None:
        stdout = StringIO()
        with redirect_stdout(stdout):
            exit_code = cli.main(
                [
                    "decompose",
                    "系统研究 TP53 与前列腺癌 PFS 的预后关系。",
                    "--provider",
                    "openai",
                ]
            )
        self.assertEqual(exit_code, 2)
        self.assertEqual(json.loads(stdout.getvalue())["status"], "PROVIDER_CONFIGURATION_ERROR")

    def test_openai_cli_without_api_key_fails_before_writing_artifacts(self) -> None:
        stdout = StringIO()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": ""}),
                redirect_stdout(stdout),
            ):
                exit_code = cli.main(
                    [
                        "decompose",
                        "系统研究 TP53 与前列腺癌 PFS 的预后关系。",
                        "--provider",
                        "openai",
                        "--task-id",
                        "provider-no-key",
                        "--runs-root",
                        str(runs_root),
                    ]
                )
            self.assertEqual(exit_code, 2)
            output = json.loads(stdout.getvalue())
            self.assertEqual(output["status"], "PROVIDER_CONFIGURATION_ERROR")
            self.assertIn("OPENAI_API_KEY", output["error"])
            self.assertFalse(runs_root.exists())

    def test_openai_cli_reports_configuration_error_raised_during_extraction(self) -> None:
        class _BrokenSchemaProvider:
            last_receipt = None

            def extract_research_intent(self, payload: object) -> dict[str, object]:
                del payload
                raise OpenAIProviderConfigurationError(
                    "ResearchIntent candidate schema is unavailable or invalid"
                )

        stdout = StringIO()
        with (
            patch.object(
                cli,
                "OpenAIResearchIntentClient",
                return_value=_BrokenSchemaProvider(),
            ),
            redirect_stdout(stdout),
        ):
            exit_code = cli.main(
                [
                    "decompose",
                    "系统研究 TP53 与前列腺癌 PFS 的预后关系。",
                    "--provider",
                    "openai",
                    "--task-id",
                    "provider-broken-schema",
                    "--compact",
                ]
            )
        self.assertEqual(exit_code, 2)
        output = json.loads(stdout.getvalue())
        self.assertEqual(output["status"], "PROVIDER_CONFIGURATION_ERROR")
        self.assertIn("schema", output["error"])

    def test_openai_cli_failure_reports_absolute_runs_root(self) -> None:
        class _FailedProvider:
            last_receipt = None

            def extract_research_intent(self, payload: object) -> dict[str, object]:
                del payload
                raise OpenAIProviderCallError(
                    "OpenAI ResearchIntent call failed: RuntimeError",
                    call_id="provider_call_cli_failure",
                    receipt_path=(
                        "provider-cli-failure/provider_calls/"
                        "provider_call_cli_failure/receipt.json"
                    ),
                )

        stdout = StringIO()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "custom-runs"
            with (
                patch.object(
                    cli,
                    "OpenAIResearchIntentClient",
                    return_value=_FailedProvider(),
                ),
                redirect_stdout(stdout),
            ):
                exit_code = cli.main(
                    [
                        "decompose",
                        "系统研究 TP53 与前列腺癌 PFS 的预后关系。",
                        "--provider",
                        "openai",
                        "--task-id",
                        "provider-cli-failure",
                        "--runs-root",
                        str(runs_root),
                        "--compact",
                    ]
                )
            self.assertEqual(exit_code, 1)
            output = json.loads(stdout.getvalue())
            self.assertEqual(output["status"], "PROVIDER_CALL_FAILED")
            self.assertEqual(output["runs_root"], str(runs_root.resolve()))
            self.assertEqual(
                output["receipt_path"],
                "provider-cli-failure/provider_calls/"
                "provider_call_cli_failure/receipt.json",
            )

    def test_openai_cli_wraps_graph_with_provider_receipt(self) -> None:
        receipt = SimpleNamespace(
            to_dict=lambda: {
                "schema_version": "1.0.0",
                "call_id": "provider_call_cli",
                "status": "SUCCESS",
            }
        )

        class _CliProvider:
            last_receipt = receipt

            def extract_research_intent(self, payload: object) -> dict[str, object]:
                del payload
                return _intent_candidate()

        stdout = StringIO()
        with (
            patch.object(cli, "OpenAIResearchIntentClient", return_value=_CliProvider()),
            redirect_stdout(stdout),
        ):
            exit_code = cli.main(
                [
                    "decompose",
                    "系统研究 TP53 与前列腺癌 PFS 的预后关系。",
                    "--provider",
                    "openai",
                    "--task-id",
                    "provider-cli-test",
                    "--compact",
                ]
            )
        self.assertEqual(exit_code, 0)
        output = json.loads(stdout.getvalue())
        self.assertEqual(output["status"], "INTENT_EXTRACTED_QUESTION_GRAPH_CANDIDATE")
        self.assertEqual(output["runs_root"], str(Path("runs").resolve()))
        self.assertEqual(output["provider_call"]["call_id"], "provider_call_cli")
        self.assertEqual(
            output["research_question_graph"]["intent"]["source"],
            "STRUCTURED_MODEL",
        )
        self.assertEqual(
            output["research_question_graph"]["source"],
            "PLAYBOOK_FALLBACK",
        )


if __name__ == "__main__":
    unittest.main()
