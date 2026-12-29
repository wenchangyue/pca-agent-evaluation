"""Bounded OpenAI Responses adapters with immutable call provenance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.decomposition.prompts import (
    RESEARCH_INTENT_SYSTEM_RULES,
    SCIENTIFIC_DECOMPOSER_SYSTEM_RULES,
    question_graph_provider_input_payload,
    question_graph_request_payload,
)
from pca_research_agent.planning.focus_prompts import (
    FOCUSED_PLAN_REVIEW_SYSTEM_RULES,
    FOCUSED_PLAN_SELECTION_SYSTEM_RULES,
    focused_plan_review_provider_input_payload,
    focused_plan_review_request_payload,
    focused_plan_selection_provider_input_payload,
    focused_plan_selection_request_payload,
)
from pca_research_agent.planning.replan_prompts import (
    REPLAN_RECOMMENDATION_SYSTEM_RULES,
    replan_recommendation_provider_input_payload,
    replan_recommendation_request_payload,
)
from pca_research_agent.providers.scientific_contracts import (
    SCIENTIFIC_CONTRACTS,
    scientific_candidate_schema,
    scientific_instructions,
    scientific_provider_input,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.review.prompts import (
    SCIENTIFIC_REVIEW_SYSTEM_RULES,
    SCIENTIFIC_REVIEW_SYSTEM_RULES_V1,
    scientific_review_provider_input_payload,
    scientific_review_request_payload,
)
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

DEFAULT_OPENAI_MODEL = "gpt-5.6-sol"
DEFAULT_REASONING_EFFORT = "medium"
RESEARCH_INTENT_PROMPT_VERSION = "research_intent.v1"
QUESTION_GRAPH_PROMPT_VERSION = "question_graph.v1"
SCIENTIFIC_REVIEW_PROMPT_VERSION = "scientific_review.v2"
FOCUSED_PLAN_SELECTION_PROMPT_VERSION = "focused_plan_selection.v1"
FOCUSED_PLAN_REVIEW_PROMPT_VERSION = "focused_plan_scientific_review.v1"
REPLAN_RECOMMENDATION_PROMPT_VERSION = "replan_recommendation.v1"
_RESEARCH_INTENT_OPERATION = "research_intent_extraction"
_QUESTION_GRAPH_OPERATION = "question_graph_composition"
_SCIENTIFIC_REVIEW_OPERATION = "scientific_review"
_FOCUSED_PLAN_SELECTION_OPERATION = "focused_plan_selection"
_FOCUSED_PLAN_REVIEW_OPERATION = "focused_plan_scientific_review"
_REPLAN_RECOMMENDATION_OPERATION = "replan_recommendation"
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PROVIDER_CALL_ID = re.compile(r"^provider_call_[A-Za-z0-9._-]{1,114}$")
_SECRET = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_REASONING_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
_API_SCHEMA_OMIT = frozenset(
    {
        "$schema",
        "$id",
        "title",
        "description",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minimum",
        "maximum",
        "multipleOf",
        "minItems",
        "maxItems",
        "uniqueItems",
        "allOf",
        "not",
        "dependentRequired",
        "dependentSchemas",
        "if",
        "then",
        "else",
    }
)


class OpenAIProviderConfigurationError(ValueError):
    """Raised before a provider call when configuration is unusable."""


class OpenAIProviderCallError(RuntimeError):
    """Raised after a provider call or response validation fails closed."""

    def __init__(self, message: str, *, call_id: str, receipt_path: str | None) -> None:
        super().__init__(message)
        self.call_id = call_id
        self.receipt_path = receipt_path


class ProviderCallStoreError(RuntimeError):
    """Raised when an immutable provider-call bundle cannot be persisted."""


class _ResponsesResource(Protocol):
    def create(self, **kwargs: Any) -> Any:
        """Create one Responses API response."""


class _OpenAIClient(Protocol):
    responses: _ResponsesResource


@dataclass(frozen=True, slots=True)
class OpenAIProviderConfig:
    """Explicit configuration for a bounded OpenAI Responses call."""

    model: str = DEFAULT_OPENAI_MODEL
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    timeout_seconds: float = 120.0
    max_retries: int = 2
    max_output_tokens: int = 8192

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise OpenAIProviderConfigurationError("OpenAI model must not be empty")
        if self.reasoning_effort not in _REASONING_EFFORTS:
            raise OpenAIProviderConfigurationError(
                "OpenAI reasoning effort must be one of "
                f"{', '.join(sorted(_REASONING_EFFORTS))}"
            )
        if self.timeout_seconds <= 0:
            raise OpenAIProviderConfigurationError("OpenAI timeout must be positive")
        if not 0 <= self.max_retries <= 5:
            raise OpenAIProviderConfigurationError("OpenAI max_retries must be between 0 and 5")
        if not 256 <= self.max_output_tokens <= 128_000:
            raise OpenAIProviderConfigurationError(
                "OpenAI max_output_tokens must be between 256 and 128000"
            )


@dataclass(frozen=True, slots=True)
class ProviderCallReceipt:
    schema_version: str
    call_id: str
    task_id: str
    provider: str
    operation: str
    status: str
    started_at_utc: str
    completed_at_utc: str
    duration_ms: int
    model_requested: str
    model_returned: str | None
    reasoning_effort: str
    prompt_version: str
    response_id: str | None
    request_id: str | None
    usage: dict[str, Any]
    request_artifact: dict[str, Any]
    outcome_artifact: dict[str, Any]
    error: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProviderCallBundle:
    receipt: ProviderCallReceipt
    request: dict[str, Any]
    outcome: dict[str, Any]
    receipt_artifact: dict[str, Any]


class ProviderCallStore:
    """Persist one terminal provider call as a private immutable bundle."""

    def __init__(self, runs_root: Path, *, schema_root: Path | None = None) -> None:
        self._runs_root = runs_root.resolve()
        self._schema_root = schema_root or resource_root() / "schemas"

    def persist(
        self,
        *,
        task_id: str,
        call_id: str,
        request_payload: Mapping[str, Any],
        outcome_payload: Mapping[str, Any],
        receipt_fields: Mapping[str, Any],
    ) -> ProviderCallReceipt:
        _validate_component(task_id, "task_id")
        _validate_component(call_id, "call_id")
        request_content = _canonical_json_bytes(request_payload)
        outcome_content = _canonical_json_bytes(outcome_payload)
        target = self._bundle_path(task_id, call_id)
        relative_root = target.relative_to(self._runs_root)
        request_reference = _artifact_reference(
            "provider_request",
            (relative_root / "request.json").as_posix(),
            request_content,
        )
        outcome_reference = _artifact_reference(
            "provider_response" if receipt_fields["status"] == "SUCCESS" else "provider_error",
            (relative_root / "response.json").as_posix(),
            outcome_content,
        )
        receipt = ProviderCallReceipt(
            **dict(receipt_fields),
            request_artifact=request_reference,
            outcome_artifact=outcome_reference,
        )
        receipt_payload = receipt.to_dict()
        self._validate_receipt(receipt_payload)
        receipt_content = _canonical_json_bytes(receipt_payload)

        if target.exists():
            raise ProviderCallStoreError(f"Provider call already exists: {call_id}")
        parent = target.parent
        self._prepare_private_parent(parent)
        staging = Path(tempfile.mkdtemp(prefix=f".{call_id}.", dir=parent))
        os.chmod(staging, 0o700)
        published = False
        try:
            _write_private_file(staging / "request.json", request_content)
            _write_private_file(staging / "response.json", outcome_content)
            _write_private_file(staging / "receipt.json", receipt_content)
            _fsync_directory(staging)
            staging.rename(target)
            published = True
            _fsync_directory(parent)
            self._verify_bundle(target, request_content, outcome_content, receipt_content)
        except Exception:
            if published and target.exists():
                shutil.rmtree(target)
                _fsync_directory(parent)
            elif staging.exists():
                shutil.rmtree(staging)
            raise
        return receipt

    def load(self, *, task_id: str, call_id: str) -> ProviderCallBundle:
        """Deeply verify one persisted provider call and its receipt."""

        if call_id.startswith("provider_call_subscription_"):
            from pca_research_agent.providers.subscription_receipts import SubscriptionCallStore

            return SubscriptionCallStore(self._runs_root, schema_root=self._schema_root).load(
                task_id=task_id, call_id=call_id,
            )

        try:
            _validate_component(task_id, "task_id")
            _validate_component(call_id, "call_id")
        except OpenAIProviderConfigurationError as error:
            raise ProviderCallStoreError("Provider call identity is invalid") from error
        target = self._bundle_path(task_id, call_id)
        try:
            actual_names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise ProviderCallStoreError("Cannot enumerate provider call bundle") from error
        expected_names = {"request.json", "response.json", "receipt.json"}
        if actual_names != expected_names:
            raise ProviderCallStoreError(
                "Provider call bundle contains unindexed or missing files"
            )

        request, request_content = _read_private_json(target / "request.json")
        outcome, outcome_content = _read_private_json(target / "response.json")
        receipt_payload, receipt_content = _read_private_json(target / "receipt.json")
        if request_content != _canonical_json_bytes(request):
            raise ProviderCallStoreError("Provider request is not canonical JSON")
        if outcome_content != _canonical_json_bytes(outcome):
            raise ProviderCallStoreError("Provider outcome is not canonical JSON")
        if receipt_content != _canonical_json_bytes(receipt_payload):
            raise ProviderCallStoreError("Provider receipt is not canonical JSON")
        self._validate_receipt(receipt_payload)

        expected_request = _artifact_reference(
            "provider_request",
            (target / "request.json").relative_to(self._runs_root).as_posix(),
            request_content,
        )
        expected_outcome = _artifact_reference(
            (
                "provider_response"
                if receipt_payload["status"] == "SUCCESS"
                else "provider_error"
            ),
            (target / "response.json").relative_to(self._runs_root).as_posix(),
            outcome_content,
        )
        if receipt_payload["request_artifact"] != expected_request:
            raise ProviderCallStoreError(
                "Provider request reference failed integrity verification"
            )
        if receipt_payload["outcome_artifact"] != expected_outcome:
            raise ProviderCallStoreError(
                "Provider outcome reference failed integrity verification"
            )
        if (
            request.get("schema_version") != receipt_payload["schema_version"]
            or outcome.get("schema_version") != receipt_payload["schema_version"]
            or receipt_payload["task_id"] != task_id
            or receipt_payload["call_id"] != call_id
            or request.get("task_id") != task_id
            or request.get("call_id") != call_id
            or request.get("provider") != receipt_payload["provider"]
            or request.get("operation") != receipt_payload["operation"]
            or outcome.get("call_id") != call_id
        ):
            raise ProviderCallStoreError("Provider call identity failed integrity verification")
        request_body = request.get("request_body")
        input_payload = request.get("input_payload")
        request_reasoning = (
            request_body.get("reasoning")
            if isinstance(request_body, Mapping)
            else None
        )
        if (
            request.get("started_at_utc") != receipt_payload["started_at_utc"]
            or request.get("prompt_version") != receipt_payload["prompt_version"]
            or not isinstance(request_body, Mapping)
            or request_body.get("model") != receipt_payload["model_requested"]
            or not isinstance(request_reasoning, Mapping)
            or request_reasoning.get("effort")
            != receipt_payload["reasoning_effort"]
            or not isinstance(input_payload, Mapping)
            or _request_input_text(request_body)
            != json.dumps(input_payload, ensure_ascii=False, sort_keys=True)
        ):
            raise ProviderCallStoreError(
                "Provider request metadata failed integrity verification"
            )
        self._validate_request_contract(
            request_body=request_body,
            receipt_payload=receipt_payload,
        )
        sdk_response = outcome.get("sdk_response")
        if receipt_payload["status"] == "SUCCESS":
            if (
                receipt_payload["error"] is not None
                or "parsed_output" not in outcome
                or not isinstance(sdk_response, Mapping)
                or sdk_response.get("id") != receipt_payload["response_id"]
                or sdk_response.get("model") != receipt_payload["model_returned"]
                or sdk_response.get("status") != "completed"
            ):
                raise ProviderCallStoreError(
                    "Successful provider call has inconsistent terminal artifacts"
                )
        elif (
            not isinstance(receipt_payload["error"], dict)
            or outcome.get("error") != receipt_payload["error"]
            or (
                sdk_response is not None
                and (
                    not isinstance(sdk_response, Mapping)
                    or sdk_response.get("id") != receipt_payload["response_id"]
                    or sdk_response.get("model") != receipt_payload["model_returned"]
                )
            )
        ):
            raise ProviderCallStoreError(
                "Failed provider call has inconsistent terminal artifacts"
            )

        try:
            receipt = ProviderCallReceipt(**receipt_payload)
        except TypeError as error:
            raise ProviderCallStoreError("Provider receipt fields are invalid") from error
        receipt_artifact = {
            **_artifact_reference(
                "provider_call_receipt",
                (target / "receipt.json").relative_to(self._runs_root).as_posix(),
                receipt_content,
            ),
            "media_type": "application/json",
        }
        return ProviderCallBundle(
            receipt=receipt,
            request=request,
            outcome=outcome,
            receipt_artifact=receipt_artifact,
        )

    def exists(self, *, task_id: str, call_id: str) -> bool:
        """Return whether an exact call path exists without weakening deep load checks."""

        try:
            _validate_component(task_id, "task_id")
            _validate_component(call_id, "call_id")
        except OpenAIProviderConfigurationError as error:
            raise ProviderCallStoreError("Provider call identity is invalid") from error
        return self._bundle_path(task_id, call_id).exists()

    def receipt_path(self, task_id: str, call_id: str) -> str:
        return (
            self._bundle_path(task_id, call_id) / "receipt.json"
        ).relative_to(self._runs_root).as_posix()

    def _prepare_private_parent(self, parent: Path) -> None:
        self._runs_root.mkdir(parents=True, exist_ok=True)
        current = self._runs_root
        for component in parent.relative_to(self._runs_root).parts:
            current = current / component
            if current.exists():
                if current.is_symlink() or not current.is_dir():
                    raise ProviderCallStoreError(
                        "Provider call parent contains a symlink or non-directory"
                    )
                continue
            try:
                current.mkdir(mode=0o700)
            except FileExistsError:
                if current.is_symlink() or not current.is_dir():
                    raise ProviderCallStoreError(
                        "Provider call parent changed during creation"
                    ) from None
            _fsync_directory(current.parent)

    def _verify_bundle(
        self,
        target: Path,
        request_content: bytes,
        outcome_content: bytes,
        receipt_content: bytes,
    ) -> None:
        expected = {
            "request.json": request_content,
            "response.json": outcome_content,
            "receipt.json": receipt_content,
        }
        if {path.name for path in target.iterdir()} != set(expected):
            raise ProviderCallStoreError("Provider call bundle contains unexpected files")
        for name, content in expected.items():
            path = target / name
            stat = path.lstat()
            if path.is_symlink() or not path.is_file() or stat.st_nlink != 1:
                raise ProviderCallStoreError("Provider call artifact is not a private regular file")
            if path.read_bytes() != content:
                raise ProviderCallStoreError("Provider call artifact failed integrity verification")

    def _validate_receipt(self, payload: Mapping[str, Any]) -> None:
        try:
            schema = json.loads(
                (self._schema_root / "provider_call_receipt.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (
            OSError,
            json.JSONDecodeError,
            RecursionError,
            SchemaError,
            ValidationError,
        ) as error:
            raise ProviderCallStoreError("Provider call receipt failed schema validation") from error

    def _validate_request_contract(
        self,
        *,
        request_body: Mapping[str, Any],
        receipt_payload: Mapping[str, Any],
    ) -> None:
        operation = receipt_payload.get("operation")
        if operation == _RESEARCH_INTENT_OPERATION:
            instructions = RESEARCH_INTENT_SYSTEM_RULES
            prompt_version = RESEARCH_INTENT_PROMPT_VERSION
            schema_filename = "research_intent_candidate.schema.json"
            schema_name = "research_intent_candidate"
        elif operation == _QUESTION_GRAPH_OPERATION:
            instructions = SCIENTIFIC_DECOMPOSER_SYSTEM_RULES
            prompt_version = QUESTION_GRAPH_PROMPT_VERSION
            schema_filename = "question_graph_candidate.schema.json"
            schema_name = "question_graph_candidate"
        elif operation == _SCIENTIFIC_REVIEW_OPERATION:
            prompt_version = str(receipt_payload.get("prompt_version", ""))
            if prompt_version == "scientific_review.v1":
                instructions = SCIENTIFIC_REVIEW_SYSTEM_RULES_V1
            elif prompt_version == SCIENTIFIC_REVIEW_PROMPT_VERSION:
                instructions = SCIENTIFIC_REVIEW_SYSTEM_RULES
            else:
                raise ProviderCallStoreError(
                    "ScientificReview prompt version is not supported"
                )
            schema_filename = "scientific_review_candidate.schema.json"
            schema_name = "scientific_review_candidate"
        elif operation == _FOCUSED_PLAN_SELECTION_OPERATION:
            instructions = FOCUSED_PLAN_SELECTION_SYSTEM_RULES
            prompt_version = FOCUSED_PLAN_SELECTION_PROMPT_VERSION
            schema_filename = "focused_plan_selection_candidate.schema.json"
            schema_name = "focused_plan_selection_candidate"
        elif operation == _FOCUSED_PLAN_REVIEW_OPERATION:
            instructions = FOCUSED_PLAN_REVIEW_SYSTEM_RULES
            prompt_version = FOCUSED_PLAN_REVIEW_PROMPT_VERSION
            schema_filename = "scientific_review_candidate.schema.json"
            schema_name = "scientific_review_candidate"
        elif operation == _REPLAN_RECOMMENDATION_OPERATION:
            instructions = REPLAN_RECOMMENDATION_SYSTEM_RULES
            prompt_version = REPLAN_RECOMMENDATION_PROMPT_VERSION
            schema_filename = "replan_recommendation_candidate.schema.json"
            schema_name = "replan_recommendation_candidate"
        elif operation in SCIENTIFIC_CONTRACTS:
            schema_filename, prompt_version = SCIENTIFIC_CONTRACTS[operation]
            instructions = scientific_instructions(operation)
            schema_name = operation + "_candidate"
        else:
            raise ProviderCallStoreError("Provider operation is not supported")
        try:
            schema = json.loads(
                (self._schema_root / schema_filename).read_text(encoding="utf-8")
            )
            check_schema(schema)
            if operation in SCIENTIFIC_CONTRACTS:
                schema = scientific_candidate_schema(schema)
        except (OSError, json.JSONDecodeError, SchemaError) as error:
            raise ProviderCallStoreError(
                "Provider request contract schema is unavailable or invalid"
            ) from error
        expected_text = {
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": _openai_schema_subset(schema),
            }
        }
        if (
            receipt_payload.get("prompt_version") != prompt_version
            or request_body.get("instructions") != instructions
            or request_body.get("text") != expected_text
            or request_body.get("store") is not False
            or request_body.get("truncation") != "disabled"
            or "tools" in request_body
            or "tool_choice" in request_body
            or ("prompt_cache_options" in request_body
                and request_body["prompt_cache_options"] != {"mode": "explicit"})
        ):
            raise ProviderCallStoreError(
                "Provider request contract failed integrity verification"
            )

    def _bundle_path(self, task_id: str, call_id: str) -> Path:
        target = (self._runs_root / task_id / "provider_calls" / call_id).resolve()
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise ProviderCallStoreError("Provider call path escapes runs root") from error
        return target


class _OpenAIStructuredResponsesClient:
    """Share one fail-closed Responses call and receipt implementation."""

    def __init__(
        self,
        *,
        task_id: str,
        runs_root: Path,
        config: OpenAIProviderConfig | None = None,
        client: _OpenAIClient | None = None,
        schema_root: Path | None = None,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] | None = None,
        call_id_factory: Callable[[], str] | None = None,
        before_call: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        _validate_component(task_id, "task_id")
        self._task_id = task_id
        self._config = config or OpenAIProviderConfig()
        self._schema_root = schema_root or resource_root() / "schemas"
        self._store = ProviderCallStore(runs_root, schema_root=self._schema_root)
        self._client = client or self._build_client()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._monotonic = monotonic or time.monotonic
        self._call_id_factory = call_id_factory or (
            lambda: f"provider_call_{uuid.uuid4().hex[:16]}"
        )
        self.last_receipt: ProviderCallReceipt | None = None
        self._before_call = before_call

    def _call_structured(
        self,
        payload: Mapping[str, Any],
        *,
        instructions: str,
        operation: str,
        prompt_version: str,
        schema_filename: str,
        schema_format_name: str,
        output_label: str,
    ) -> Mapping[str, Any]:
        self.last_receipt = None
        call_id = self._call_id_factory()
        _validate_provider_call_id(call_id)
        started_at = _utc_timestamp(self._clock())
        started_monotonic = self._monotonic()
        schema = self._load_candidate_schema(
            schema_filename=schema_filename,
            output_label=output_label,
        )
        if operation in SCIENTIFIC_CONTRACTS:
            schema = scientific_candidate_schema(schema)
        request_body = {
            "model": self._config.model,
            "instructions": instructions,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                        }
                    ],
                }
            ],
            "reasoning": {"effort": self._config.reasoning_effort},
            "max_output_tokens": self._config.max_output_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema_format_name,
                    "strict": True,
                    "schema": _openai_schema_subset(schema),
                }
            },
            "store": False,
            "truncation": "disabled",
        }
        request_artifact = {
            "schema_version": "1.0.0",
            "call_id": call_id,
            "task_id": self._task_id,
            "provider": "OpenAI",
            "operation": operation,
            "started_at_utc": started_at,
            "prompt_version": prompt_version,
            "input_payload": dict(payload),
            "request_body": request_body,
        }

        cache_mode = getattr(self._config, "prompt_cache_mode", None)
        if cache_mode is not None:
            if cache_mode != "explicit":
                raise OpenAIProviderConfigurationError("Only explicit no-breakpoint caching is supported")
            request_body["prompt_cache_options"] = {"mode": "explicit"}

        if self._before_call is not None:
            if getattr(self._client, "max_retries", None) != 0:
                raise OpenAIProviderConfigurationError(
                    "Budgeted calls require a client with max_retries=0"
                )
            request_body["service_tier"] = "default"
            # The trusted hook must persist its reservation before returning.
            # A copy prevents the hook from changing the request after hashing it.
            request_bytes = _canonical_json_bytes(request_artifact)
            hook_request = json.loads(request_bytes)
            self._before_call(hook_request)
            if _canonical_json_bytes(hook_request) != request_bytes:
                raise OpenAIProviderConfigurationError(
                    "Budget hook must not rewrite the provider request"
                )

        response: Any | None = None
        try:
            response = self._client.responses.create(**request_body)
            response_payload = _response_to_dict(response)
            parsed = self._parse_response(
                response,
                schema,
                output_label=output_label,
            )
            completed_at, duration_ms = self._completion(started_monotonic)
            receipt = self._persist(
                call_id=call_id,
                request_artifact=request_artifact,
                outcome_payload={
                    "schema_version": "1.0.0",
                    "call_id": call_id,
                    "sdk_response": response_payload,
                    "parsed_output": parsed,
                },
                status="SUCCESS",
                started_at=started_at,
                completed_at=completed_at,
                duration_ms=duration_ms,
                response=response,
                error=None,
                operation=operation,
                prompt_version=prompt_version,
            )
            self.last_receipt = receipt
            return parsed
        except ProviderCallStoreError as error:
            raise OpenAIProviderCallError(
                "OpenAI call completed but its receipt could not be persisted",
                call_id=call_id,
                receipt_path=None,
            ) from error
        except Exception as error:
            completed_at, duration_ms = self._completion(started_monotonic)
            safe_error = _safe_error(error)
            outcome = {
                "schema_version": "1.0.0",
                "call_id": call_id,
                "error": safe_error,
            }
            if response is not None:
                outcome["sdk_response"] = _response_to_dict(response)
            try:
                receipt = self._persist(
                    call_id=call_id,
                    request_artifact=request_artifact,
                    outcome_payload=outcome,
                    status="FAILED",
                    started_at=started_at,
                    completed_at=completed_at,
                    duration_ms=duration_ms,
                    response=response,
                    error=safe_error,
                    operation=operation,
                    prompt_version=prompt_version,
                )
            except ProviderCallStoreError as store_error:
                raise OpenAIProviderCallError(
                    "OpenAI call failed and its receipt could not be persisted",
                    call_id=call_id,
                    receipt_path=None,
                ) from store_error
            self.last_receipt = receipt
            raise OpenAIProviderCallError(
                f"OpenAI {output_label} call failed: {safe_error['error_type']}",
                call_id=call_id,
                receipt_path=self._store.receipt_path(self._task_id, call_id),
            ) from error

    def _parse_response(
        self,
        response: Any,
        schema: Mapping[str, Any],
        *,
        output_label: str,
    ) -> dict[str, Any]:
        status = str(getattr(response, "status", ""))
        if status != "completed":
            raise ValueError(f"OpenAI response did not complete: {status or 'UNKNOWN'}")
        if getattr(response, "error", None) is not None:
            raise ValueError("OpenAI response contains an error")
        output_text = getattr(response, "output_text", None)
        if not isinstance(output_text, str) or not output_text.strip():
            raise ValueError("OpenAI response has no structured output text")
        try:
            parsed = json.loads(output_text)
        except json.JSONDecodeError as error:
            raise ValueError("OpenAI structured output is not valid JSON") from error
        if not isinstance(parsed, dict):
            raise TypeError("OpenAI structured output must be an object")
        try:
            Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(parsed)
        except ValidationError as error:
            raise ValueError(
                f"OpenAI structured output failed {output_label} schema"
            ) from error
        return parsed

    def _persist(
        self,
        *,
        call_id: str,
        request_artifact: Mapping[str, Any],
        outcome_payload: Mapping[str, Any],
        status: str,
        started_at: str,
        completed_at: str,
        duration_ms: int,
        response: Any | None,
        error: Mapping[str, Any] | None,
        operation: str,
        prompt_version: str,
    ) -> ProviderCallReceipt:
        return self._store.persist(
            task_id=self._task_id,
            call_id=call_id,
            request_payload=request_artifact,
            outcome_payload=outcome_payload,
            receipt_fields={
                "schema_version": "1.0.0",
                "call_id": call_id,
                "task_id": self._task_id,
                "provider": "OpenAI",
                "operation": operation,
                "status": status,
                "started_at_utc": started_at,
                "completed_at_utc": completed_at,
                "duration_ms": duration_ms,
                "model_requested": self._config.model,
                "model_returned": _optional_string(getattr(response, "model", None)),
                "reasoning_effort": self._config.reasoning_effort,
                "prompt_version": prompt_version,
                "response_id": _optional_string(getattr(response, "id", None)),
                "request_id": _optional_string(
                    getattr(response, "_request_id", None)
                    if response is not None
                    else (error or {}).get("request_id")
                ),
                "usage": _normalize_usage(getattr(response, "usage", None)),
                "error": dict(error) if error is not None else None,
            },
        )

    def _load_candidate_schema(
        self,
        *,
        schema_filename: str,
        output_label: str,
    ) -> dict[str, Any]:
        try:
            schema = json.loads(
                (self._schema_root / schema_filename).read_text(
                    encoding="utf-8"
                )
            )
            check_schema(schema)
        except (OSError, json.JSONDecodeError, SchemaError) as error:
            raise OpenAIProviderConfigurationError(
                f"{output_label} candidate schema is unavailable or invalid"
            ) from error
        return schema

    def _completion(self, started_monotonic: float) -> tuple[str, int]:
        completed_at = _utc_timestamp(self._clock())
        duration_ms = max(0, round((self._monotonic() - started_monotonic) * 1000))
        return completed_at, duration_ms

    def _build_client(self) -> _OpenAIClient:
        try:
            from openai import OpenAI

            return OpenAI(
                timeout=self._config.timeout_seconds,
                max_retries=self._config.max_retries,
            )
        except Exception as error:
            raise OpenAIProviderConfigurationError(
                "OpenAI client initialization failed; configure OPENAI_API_KEY"
            ) from error


class OpenAIScientificWorkflowClient(_OpenAIStructuredResponsesClient):
    """Transport native scientific requests; success is not scientific approval."""

    def execute_scientific_request(self, operation: str, request: Mapping[str, Any]):
        if operation not in SCIENTIFIC_CONTRACTS:
            raise ValueError("Unsupported scientific operation")
        if self._before_call is None:
            raise OpenAIProviderConfigurationError("Scientific calls require a task reservation hook")
        schema, prompt = SCIENTIFIC_CONTRACTS[operation]
        return self._call_structured(
            scientific_provider_input(operation, request),
            instructions=scientific_instructions(operation), operation=operation,
            prompt_version=prompt, schema_filename=schema,
            schema_format_name=operation + "_candidate", output_label=operation,
        )


class OpenAIResearchIntentClient(_OpenAIStructuredResponsesClient):
    """Implement the provider-neutral StructuredIntentClient contract."""

    def extract_research_intent(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._call_structured(
            payload,
            instructions=RESEARCH_INTENT_SYSTEM_RULES,
            operation=_RESEARCH_INTENT_OPERATION,
            prompt_version=RESEARCH_INTENT_PROMPT_VERSION,
            schema_filename="research_intent_candidate.schema.json",
            schema_format_name="research_intent_candidate",
            output_label="ResearchIntent",
        )


class OpenAIQuestionGraphClient(_OpenAIStructuredResponsesClient):
    """Implement the bounded StructuredQuestionGraphClient contract."""

    def compose_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        intent = payload.get("research_intent")
        candidates = payload.get("candidate_nodes")
        if (
            not isinstance(intent, Mapping)
            or not isinstance(candidates, list)
            or any(not isinstance(node, Mapping) for node in candidates)
            or dict(payload) != question_graph_request_payload(intent, candidates)
        ):
            raise OpenAIProviderConfigurationError(
                "QuestionGraph request does not match the stable composition contract"
            )
        return self._call_structured(
            question_graph_provider_input_payload(intent, candidates),
            instructions=SCIENTIFIC_DECOMPOSER_SYSTEM_RULES,
            operation=_QUESTION_GRAPH_OPERATION,
            prompt_version=QUESTION_GRAPH_PROMPT_VERSION,
            schema_filename="question_graph_candidate.schema.json",
            schema_format_name="question_graph_candidate",
            output_label="QuestionGraph",
        )


class OpenAIScientificReviewClient(_OpenAIStructuredResponsesClient):
    """Implement a no-tools StructuredScientificReviewClient contract."""

    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        graph = payload.get("research_question_graph")
        if (
            not isinstance(graph, Mapping)
            or dict(payload) != scientific_review_request_payload(graph)
        ):
            raise OpenAIProviderConfigurationError(
                "ScientificReview request does not match the stable reviewer contract"
            )
        return self._call_structured(
            scientific_review_provider_input_payload(graph),
            instructions=SCIENTIFIC_REVIEW_SYSTEM_RULES,
            operation=_SCIENTIFIC_REVIEW_OPERATION,
            prompt_version=SCIENTIFIC_REVIEW_PROMPT_VERSION,
            schema_filename="scientific_review_candidate.schema.json",
            schema_format_name="scientific_review_candidate",
            output_label="ScientificReview",
        )


class OpenAIFocusedPlanSelectionClient(_OpenAIStructuredResponsesClient):
    """Select only exact applicable Capability versions for one limited focus."""

    def select_focused_plan(
        self,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        graph = payload.get("research_question_graph")
        review = payload.get("scientific_review")
        retrieval = payload.get("capability_retrieval")
        runtime_eligible = payload.get("runtime_eligible_selections")
        if (
            not isinstance(graph, Mapping)
            or not isinstance(review, Mapping)
            or not isinstance(retrieval, Mapping)
            or not isinstance(runtime_eligible, list)
            or dict(payload)
            != focused_plan_selection_request_payload(
                graph,
                review,
                retrieval,
                runtime_eligible,
            )
        ):
            raise OpenAIProviderConfigurationError(
                "FocusedPlan selection request does not match the stable contract"
            )
        try:
            provider_input = focused_plan_selection_provider_input_payload(
                graph,
                review,
                retrieval,
                runtime_eligible,
            )
        except (TypeError, ValueError) as error:
            raise OpenAIProviderConfigurationError(
                "FocusedPlan runtime-eligible selection contract is invalid"
            ) from error
        return self._call_structured(
            provider_input,
            instructions=FOCUSED_PLAN_SELECTION_SYSTEM_RULES,
            operation=_FOCUSED_PLAN_SELECTION_OPERATION,
            prompt_version=FOCUSED_PLAN_SELECTION_PROMPT_VERSION,
            schema_filename="focused_plan_selection_candidate.schema.json",
            schema_format_name="focused_plan_selection_candidate",
            output_label="FocusedPlanSelection",
        )


class OpenAIFocusedPlanReviewClient(_OpenAIStructuredResponsesClient):
    """Review one limited focus together with every explicit omission."""

    def review_question_graph(
        self,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        graph = payload.get("research_question_graph")
        focus_provenance = payload.get("focus_provenance")
        if not isinstance(graph, Mapping) or not isinstance(
            focus_provenance,
            Mapping,
        ):
            raise OpenAIProviderConfigurationError(
                "FocusedPlan review request does not match the stable contract"
            )
        try:
            expected_request = focused_plan_review_request_payload(
                graph,
                focus_provenance,
            )
            provider_input = focused_plan_review_provider_input_payload(
                graph,
                focus_provenance,
            )
        except (TypeError, ValueError) as error:
            raise OpenAIProviderConfigurationError(
                "FocusedPlan review provenance contract is invalid"
            ) from error
        if dict(payload) != expected_request:
            raise OpenAIProviderConfigurationError(
                "FocusedPlan review request does not match the stable contract"
            )
        return self._call_structured(
            provider_input,
            instructions=FOCUSED_PLAN_REVIEW_SYSTEM_RULES,
            operation=_FOCUSED_PLAN_REVIEW_OPERATION,
            prompt_version=FOCUSED_PLAN_REVIEW_PROMPT_VERSION,
            schema_filename="scientific_review_candidate.schema.json",
            schema_format_name="scientific_review_candidate",
            output_label="FocusedPlanScientificReview",
        )


class OpenAIReplanRecommendationClient(_OpenAIStructuredResponsesClient):
    """Recommend one route without authoring or mutating a plan."""

    def recommend_replan(
        self,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        snapshot = payload.get("replan_snapshot")
        if not isinstance(snapshot, Mapping):
            raise OpenAIProviderConfigurationError(
                "Replan recommendation request does not match the stable contract"
            )
        try:
            expected = replan_recommendation_request_payload(snapshot)
            provider_input = replan_recommendation_provider_input_payload(snapshot)
        except (TypeError, ValueError) as error:
            raise OpenAIProviderConfigurationError(
                "Replan recommendation snapshot contract is invalid"
            ) from error
        if dict(payload) != expected:
            raise OpenAIProviderConfigurationError(
                "Replan recommendation request does not match the stable contract"
            )
        return self._call_structured(
            provider_input,
            instructions=REPLAN_RECOMMENDATION_SYSTEM_RULES,
            operation=_REPLAN_RECOMMENDATION_OPERATION,
            prompt_version=REPLAN_RECOMMENDATION_PROMPT_VERSION,
            schema_filename="replan_recommendation_candidate.schema.json",
            schema_format_name="replan_recommendation_candidate",
            output_label="ReplanRecommendation",
        )


def _openai_schema_subset(value: Any, *, property_names: bool = False) -> Any:
    if isinstance(value, Mapping):
        if property_names:
            return {
                str(key): _openai_schema_subset(item)
                for key, item in value.items()
            }
        return {
            str(key): _openai_schema_subset(
                item,
                property_names=key in {"properties", "$defs"},
            )
            for key, item in value.items()
            if key not in _API_SCHEMA_OMIT
        }
    if isinstance(value, list):
        return [_openai_schema_subset(item) for item in value]
    return value


def _response_to_dict(response: Any) -> dict[str, Any]:
    if isinstance(response, Mapping):
        return dict(response)
    to_dict = getattr(response, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, Mapping):
            return dict(payload)
    return {
        "id": _optional_string(getattr(response, "id", None)),
        "model": _optional_string(getattr(response, "model", None)),
        "status": _optional_string(getattr(response, "status", None)),
        "output_text": getattr(response, "output_text", None),
        "error": _json_safe(getattr(response, "error", None)),
        "usage": _json_safe(getattr(response, "usage", None)),
    }


def _normalize_usage(value: Any) -> dict[str, Any]:
    raw = _json_safe(value)
    if not isinstance(raw, dict):
        raw = {}
    input_details = raw.get("input_tokens_details")
    output_details = raw.get("output_tokens_details")
    if not isinstance(input_details, Mapping):
        input_details = {}
    if not isinstance(output_details, Mapping):
        output_details = {}
    return {
        "input_tokens": _optional_int(raw.get("input_tokens")),
        "cached_input_tokens": _optional_int(input_details.get("cached_tokens")),
        "cache_write_input_tokens": _optional_int(input_details.get("cache_write_tokens")),
        "output_tokens": _optional_int(raw.get("output_tokens")),
        "reasoning_output_tokens": _optional_int(output_details.get("reasoning_tokens")),
        "total_tokens": _optional_int(raw.get("total_tokens")),
        "raw": raw,
    }


def _safe_error(error: Exception) -> dict[str, Any]:
    first_line = (str(error).splitlines() or [""])[0]
    message = _SECRET.sub("[REDACTED]", first_line[:1000]).strip()
    if not message:
        message = "Provider call failed without a public error message"
    return {
        "error_type": type(error).__name__,
        "message": message,
        "status_code": _optional_int(getattr(error, "status_code", None)),
        "request_id": _optional_string(getattr(error, "request_id", None)),
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _json_safe(to_dict())
    return str(value)


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _validate_component(value: str, field_name: str) -> None:
    if not _SAFE_COMPONENT.fullmatch(value):
        raise OpenAIProviderConfigurationError(f"Invalid {field_name}")


def _validate_provider_call_id(value: str) -> None:
    if not _PROVIDER_CALL_ID.fullmatch(value):
        raise OpenAIProviderConfigurationError(
            "Invalid call_id; OpenAI calls require the provider_call_ prefix"
        )


def _request_input_text(request_body: Mapping[str, Any]) -> str | None:
    inputs = request_body.get("input")
    if not isinstance(inputs, list) or len(inputs) != 1:
        return None
    message = inputs[0]
    if not isinstance(message, Mapping):
        return None
    content = message.get("content")
    if not isinstance(content, list) or len(content) != 1:
        return None
    item = content[0]
    if (
        not isinstance(item, Mapping)
        or item.get("type") != "input_text"
        or not isinstance(item.get("text"), str)
    ):
        return None
    return str(item["text"])


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
    except (RecursionError, TypeError, ValueError) as error:
        raise ProviderCallStoreError(
            "Provider call Artifact is not strict JSON"
        ) from error


def _artifact_reference(
    artifact_type: str,
    relative_path: str,
    content: bytes,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
    }


def _write_private_file(path: Path, content: bytes) -> None:
    write_private(path, content)


def _read_private_json(path: Path) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink():
        raise ProviderCallStoreError("Provider call Artifact must not be a symlink")
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ProviderCallStoreError(
                "Provider call Artifact must be one regular, unlinked file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content.decode("utf-8"))
    except ProviderCallStoreError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ProviderCallStoreError(
            f"Cannot read provider call Artifact: {path.name}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict):
        raise ProviderCallStoreError(
            f"Provider call Artifact must be an object: {path.name}"
        )
    return payload, content


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _utc_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
