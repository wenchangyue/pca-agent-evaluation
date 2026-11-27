"""Recoverable orchestration for the three bounded OpenAI decomposition stages."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from pca_research_agent.decomposition.composer import (
    PlaybookQuestionComposer,
    QuestionGraphCompositionError,
    StructuredQuestionGraphComposer,
)
from pca_research_agent.decomposition.intent import (
    IntentExtractionError,
    StructuredResearchIntentExtractor,
)
from pca_research_agent.decomposition.playbooks import (
    PlaybookRegistry,
    PlaybookRegistryError,
)
from pca_research_agent.decomposition.prompts import (
    question_graph_provider_input_payload,
)
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.dispatcher.models import DispatchDecision, DispatchRequest
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIProviderConfig,
    OpenAIProviderConfigurationError,
    OpenAIQuestionGraphClient,
    OpenAIResearchIntentClient,
    OpenAIScientificReviewClient,
    ProviderCallReceipt,
    ProviderCallStore,
    ProviderCallStoreError,
)
from pca_research_agent.review.models import ScientificReviewStatus
from pca_research_agent.review.prompts import scientific_review_provider_input_payload
from pca_research_agent.review.service import ScientificReviewer, ScientificReviewError

_SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_ATTEMPT_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_STAGES = ("research_intent", "question_graph", "scientific_review")

ClientFactory = Callable[..., Any]


class OpenAIDecompositionOrchestrationError(RuntimeError):
    """Raised when orchestration identity or persisted state cannot be trusted."""


class OpenAIDecompositionInFlightUnknownError(
    OpenAIDecompositionOrchestrationError
):
    """Raised when a prior process may have sent a paid call without a receipt."""


class OpenAIDecompositionOrchestrator:
    """Run or resume the exact Intent → QuestionGraph → ScientificReview chain."""

    def __init__(
        self,
        *,
        runs_root: Path,
        registry_path: Path | None = None,
        intent_client_factory: ClientFactory = OpenAIResearchIntentClient,
        question_graph_client_factory: ClientFactory = OpenAIQuestionGraphClient,
        scientific_review_client_factory: ClientFactory = OpenAIScientificReviewClient,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        registry = PlaybookRegistry(registry_path)
        self._registry_path = registry.registry_path.resolve()
        self._registry_fingerprint = _registry_fingerprint(self._registry_path)
        self._intent_client_factory = intent_client_factory
        self._question_graph_client_factory = question_graph_client_factory
        self._scientific_review_client_factory = scientific_review_client_factory

    def run(
        self,
        *,
        request: DispatchRequest,
        dispatch: DispatchDecision,
        task_id: str,
        attempt_label: str,
        config: OpenAIProviderConfig,
    ) -> dict[str, Any]:
        """Run one idempotent attempt; a new paid retry needs a new attempt label."""

        _validate_identity(task_id, attempt_label)
        orchestration_id = _orchestration_id(
            request=request,
            dispatch=dispatch,
            task_id=task_id,
            attempt_label=attempt_label,
            config=config,
            registry_fingerprint=self._registry_fingerprint,
        )
        call_ids = {
            stage: _stage_call_id(orchestration_id, stage) for stage in _STAGES
        }
        intent_delegate: Any | None = None
        provider_store = ProviderCallStore(self._runs_root)
        if not provider_store.exists(
            task_id=task_id,
            call_id=call_ids["research_intent"],
        ):
            intent_delegate = self._intent_client_factory(
                task_id=task_id,
                runs_root=self._runs_root,
                config=config,
                call_id_factory=lambda: call_ids["research_intent"],
            )
        lock_path = self._lock_path(task_id, orchestration_id)
        with _FileLock(lock_path):
            result = self._run_locked(
                request=request,
                dispatch=dispatch,
                task_id=task_id,
                attempt_label=attempt_label,
                orchestration_id=orchestration_id,
                call_ids=call_ids,
                config=config,
                intent_delegate=intent_delegate,
            )
        return {"task_id": task_id, **result}

    def _run_locked(
        self,
        *,
        request: DispatchRequest,
        dispatch: DispatchDecision,
        task_id: str,
        attempt_label: str,
        orchestration_id: str,
        call_ids: Mapping[str, str],
        config: OpenAIProviderConfig,
        intent_delegate: Any | None,
    ) -> dict[str, Any]:
        stage_clients: dict[str, _ResumableStageClient] = {}
        self._assert_registry_unchanged()

        intent_client = _ResumableResearchIntentClient(
            task_id=task_id,
            call_id=call_ids["research_intent"],
            runs_root=self._runs_root,
            config=config,
            factory=self._intent_client_factory,
            delegate=intent_delegate,
        )
        stage_clients["research_intent"] = intent_client
        try:
            baseline = ScientificDecomposer(
                intent_extractor=StructuredResearchIntentExtractor(intent_client),
                question_composer=PlaybookQuestionComposer(),
                registry_path=self._registry_path,
            ).decompose(request, dispatch)
        except OpenAIProviderConfigurationError as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "research_intent",
                "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
                error,
                stage_clients,
            )
        except OpenAIProviderCallError as error:
            return self._provider_call_failure(
                orchestration_id,
                attempt_label,
                "research_intent",
                error,
                stage_clients,
            )
        except OpenAIDecompositionInFlightUnknownError as error:
            return self._inflight_unknown_failure(
                orchestration_id,
                attempt_label,
                "research_intent",
                error,
                stage_clients,
            )
        except (IntentExtractionError, PlaybookRegistryError) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "research_intent",
                "OPENAI_DECOMPOSITION_CANDIDATE_REJECTED",
                error,
                stage_clients,
            )
        except (ProviderCallStoreError, OpenAIDecompositionOrchestrationError) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "research_intent",
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
                error,
                stage_clients,
            )
        if baseline.status.value != "CANDIDATE":
            return {
                **self._base_result(
                    orchestration_id,
                    attempt_label,
                    "research_intent",
                    stage_clients,
                ),
                "status": "OPENAI_DECOMPOSITION_NOT_READY",
                "research_intent": baseline.intent.to_dict(),
                "research_question_graph": baseline.to_dict(),
                "instructions": (
                    "Resolve deterministic errors or critical ambiguities before "
                    "starting QuestionGraph composition. No later provider call ran."
                ),
            }

        graph_client = _ResumableQuestionGraphClient(
            task_id=task_id,
            call_id=call_ids["question_graph"],
            runs_root=self._runs_root,
            config=config,
            factory=self._question_graph_client_factory,
        )
        stage_clients["question_graph"] = graph_client
        try:
            self._assert_registry_unchanged()
            graph = ScientificDecomposer(
                intent_extractor=StructuredResearchIntentExtractor(
                    _StaticIntentClient(baseline.intent.to_dict())
                ),
                question_composer=StructuredQuestionGraphComposer(graph_client),
                registry_path=self._registry_path,
            ).decompose(request, dispatch)
        except OpenAIProviderConfigurationError as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "question_graph",
                "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
                error,
                stage_clients,
            )
        except OpenAIProviderCallError as error:
            return self._provider_call_failure(
                orchestration_id,
                attempt_label,
                "question_graph",
                error,
                stage_clients,
            )
        except OpenAIDecompositionInFlightUnknownError as error:
            return self._inflight_unknown_failure(
                orchestration_id,
                attempt_label,
                "question_graph",
                error,
                stage_clients,
            )
        except (IntentExtractionError, PlaybookRegistryError, QuestionGraphCompositionError) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "question_graph",
                "OPENAI_DECOMPOSITION_CANDIDATE_REJECTED",
                error,
                stage_clients,
            )
        except (ProviderCallStoreError, OpenAIDecompositionOrchestrationError) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "question_graph",
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
                error,
                stage_clients,
            )
        if graph.status.value != "CANDIDATE":
            return {
                **self._base_result(
                    orchestration_id,
                    attempt_label,
                    "question_graph",
                    stage_clients,
                ),
                "status": "OPENAI_DECOMPOSITION_CANDIDATE_REJECTED",
                "research_intent": graph.intent.to_dict(),
                "research_question_graph": graph.to_dict(),
                "instructions": (
                    "Repair the locally rejected QuestionGraph before scientific "
                    "review. No reviewer provider call ran."
                ),
            }

        review_client = _ResumableScientificReviewClient(
            task_id=task_id,
            call_id=call_ids["scientific_review"],
            runs_root=self._runs_root,
            config=config,
            factory=self._scientific_review_client_factory,
        )
        stage_clients["scientific_review"] = review_client
        try:
            self._assert_registry_unchanged()
            review = ScientificReviewer(review_client).review(graph)
        except OpenAIProviderConfigurationError as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "scientific_review",
                "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
                error,
                stage_clients,
            )
        except OpenAIProviderCallError as error:
            return self._provider_call_failure(
                orchestration_id,
                attempt_label,
                "scientific_review",
                error,
                stage_clients,
            )
        except OpenAIDecompositionInFlightUnknownError as error:
            return self._inflight_unknown_failure(
                orchestration_id,
                attempt_label,
                "scientific_review",
                error,
                stage_clients,
            )
        except ScientificReviewError as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "scientific_review",
                "OPENAI_DECOMPOSITION_CANDIDATE_REJECTED",
                error,
                stage_clients,
            )
        except (ProviderCallStoreError, OpenAIDecompositionOrchestrationError) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "scientific_review",
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
                error,
                stage_clients,
            )

        if (
            review.status is not ScientificReviewStatus.APPROVED
            or not review.can_proceed_to_capability_retrieval
        ):
            return {
                **self._base_result(
                    orchestration_id,
                    attempt_label,
                    "scientific_review",
                    stage_clients,
                ),
                "status": "OPENAI_DECOMPOSITION_REVIEW_REQUIRES_ACTION",
                "research_intent": graph.intent.to_dict(),
                "research_question_graph": graph.to_dict(),
                "scientific_review": review.to_dict(),
                "instructions": (
                    "Follow the review next_stage. A new paid attempt requires an "
                    "updated input or a different attempt_label."
                ),
            }

        try:
            self._assert_registry_unchanged()
            bundle = TaskDecompositionBundleStore(self._runs_root).persist(
                task_id=task_id,
                intent=graph.intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                research_intent_provider_call_id=(
                    intent_client.required_receipt().call_id
                ),
                question_graph_provider_call_id=(
                    graph_client.required_receipt().call_id
                ),
                scientific_review_provider_call_id=(
                    review_client.required_receipt().call_id
                ),
                allow_existing=True,
            )
        except (
            OpenAIDecompositionOrchestrationError,
            TaskDecompositionBundleStoreError,
        ) as error:
            return self._failure(
                orchestration_id,
                attempt_label,
                "bundle_persistence",
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
                error,
                stage_clients,
            )

        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                "completed",
                stage_clients,
            ),
            "status": "OPENAI_DECOMPOSITION_COMPLETED",
            "task_id": task_id,
            "research_intent": graph.intent.to_dict(),
            "research_question_graph": graph.to_dict(),
            "scientific_review": review.to_dict(),
            "decomposition_bundle": {
                "decomposition_bundle_id": bundle.decomposition_bundle_id,
                "source_type": bundle.source_type.value,
                "manifest_artifact": bundle.manifest_artifact,
                "artifact_index_artifact": bundle.artifact_index_artifact,
            },
            "instructions": (
                "Use this immutable decomposition_bundle_id for capability retrieval "
                "and planning. Do not replace any bound provider call ID."
            ),
        }

    def _provider_call_failure(
        self,
        orchestration_id: str,
        attempt_label: str,
        stage: str,
        error: OpenAIProviderCallError,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                stage,
                stage_clients,
            ),
            "status": "OPENAI_DECOMPOSITION_PROVIDER_CALL_FAILED",
            "call_id": error.call_id,
            "receipt_path": error.receipt_path,
            "error": str(error),
            "instructions": (
                "This terminal failed receipt will not be called again under the same "
                "attempt identity. Resume requires unchanged input, model, reasoning, "
                "Registry, and attempt_label; use a new attempt_label to retry."
            ),
        }

    def _inflight_unknown_failure(
        self,
        orchestration_id: str,
        attempt_label: str,
        stage: str,
        error: OpenAIDecompositionInFlightUnknownError,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                stage,
                stage_clients,
            ),
            "status": "OPENAI_DECOMPOSITION_INFLIGHT_UNKNOWN",
            "error": str(error),
            "instructions": (
                "Do not call this stage again under the same attempt. Reconcile "
                "provider-side status if possible, then use a new attempt_label only "
                "after accepting that another paid call may be required."
            ),
        }

    def _failure(
        self,
        orchestration_id: str,
        attempt_label: str,
        stage: str,
        status: str,
        error: Exception,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        return {
            **self._base_result(
                orchestration_id,
                attempt_label,
                stage,
                stage_clients,
            ),
            "status": status,
            "error": str(error),
            "instructions": (
                "No later provider stage ran. Repair this stage before continuing."
            ),
        }

    @staticmethod
    def _base_result(
        orchestration_id: str,
        attempt_label: str,
        stopped_after: str,
        stage_clients: Mapping[str, _ResumableStageClient],
    ) -> dict[str, Any]:
        provider_calls = {
            stage: client.last_receipt.to_dict()
            for stage, client in stage_clients.items()
            if client.last_receipt is not None
        }
        return {
            "schema_version": "1.0.0",
            "orchestration_id": orchestration_id,
            "attempt_label": attempt_label,
            "stopped_after": stopped_after,
            "resumed_stages": [
                stage for stage, client in stage_clients.items() if client.resumed
            ],
            "provider_calls": provider_calls,
        }

    def _lock_path(self, task_id: str, orchestration_id: str) -> Path:
        self._runs_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        task_root = self._runs_root / task_id
        if task_root.exists() and (task_root.is_symlink() or not task_root.is_dir()):
            raise OpenAIDecompositionOrchestrationError(
                "Orchestration task root is not a safe directory"
            )
        task_root.mkdir(exist_ok=True, mode=0o700)
        root = task_root / "decomposition_orchestrations"
        if root.exists() and (root.is_symlink() or not root.is_dir()):
            raise OpenAIDecompositionOrchestrationError(
                "Orchestration root is not a safe directory"
            )
        root.mkdir(exist_ok=True, mode=0o700)
        os.chmod(root, 0o700)
        return root / f".{orchestration_id}.lock"

    def _assert_registry_unchanged(self) -> None:
        if _registry_fingerprint(self._registry_path) != self._registry_fingerprint:
            raise OpenAIDecompositionOrchestrationError(
                "Playbook Registry changed during decomposition orchestration"
            )


class _StaticIntentClient:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._payload = dict(payload)

    def extract_research_intent(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        del payload
        return self._payload


class _ResumableStageClient:
    def __init__(
        self,
        *,
        task_id: str,
        call_id: str,
        runs_root: Path,
        config: OpenAIProviderConfig,
        factory: ClientFactory,
        operation: str,
        delegate: Any | None = None,
        marker_directory: str = "decomposition_orchestrations",
    ) -> None:
        self._task_id = task_id
        self._call_id = call_id
        self._runs_root = runs_root
        self._config = config
        self._factory = factory
        self._operation = operation
        self._delegate = delegate
        self._store = ProviderCallStore(runs_root)
        self._marker_root = (
            runs_root / task_id / marker_directory
        )
        self._marker_path = self._marker_root / f".{call_id}.inflight.json"
        self.last_receipt: ProviderCallReceipt | None = None
        self.resumed = False

    def required_receipt(self) -> ProviderCallReceipt:
        if self.last_receipt is None:
            raise OpenAIDecompositionOrchestrationError(
                f"{self._operation} completed without a provider receipt"
            )
        return self.last_receipt

    def _resume_or_call(
        self,
        *,
        expected_input: Mapping[str, Any],
        invoke: Callable[[Any], Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        if self._store.exists(task_id=self._task_id, call_id=self._call_id):
            bundle = self._store.load(task_id=self._task_id, call_id=self._call_id)
            if (
                bundle.receipt.operation != self._operation
                or bundle.receipt.model_requested != self._config.model
                or bundle.receipt.reasoning_effort != self._config.reasoning_effort
                or bundle.request.get("input_payload") != _json_object(expected_input)
            ):
                raise OpenAIDecompositionOrchestrationError(
                    f"Persisted {self._operation} call does not match this attempt"
                )
            self.last_receipt = bundle.receipt
            self.resumed = True
            self._remove_inflight_marker(expected_input)
            if bundle.receipt.status != "SUCCESS":
                raise OpenAIProviderCallError(
                    f"Persisted {self._operation} call previously failed",
                    call_id=self._call_id,
                    receipt_path=self._store.receipt_path(
                        self._task_id,
                        self._call_id,
                    ),
                )
            parsed = bundle.outcome.get("parsed_output")
            if not isinstance(parsed, Mapping):
                raise OpenAIDecompositionOrchestrationError(
                    f"Persisted {self._operation} output is not an object"
                )
            return dict(parsed)

        if self._inflight_marker_exists():
            self._validate_inflight_marker(expected_input)
            raise OpenAIDecompositionInFlightUnknownError(
                f"{self._operation} has an unresolved in-flight marker without a receipt"
            )

        delegate = self._delegate
        if delegate is None:
            delegate = self._factory(
                task_id=self._task_id,
                runs_root=self._runs_root,
                config=self._config,
                call_id_factory=lambda: self._call_id,
            )
        self._write_inflight_marker(expected_input)
        try:
            try:
                result = invoke(delegate)
            except OpenAIProviderConfigurationError:
                self._remove_inflight_marker(expected_input)
                raise
        finally:
            self.last_receipt = getattr(delegate, "last_receipt", None)
            if self.last_receipt is not None:
                self._remove_inflight_marker(expected_input)
        receipt = self.required_receipt()
        if receipt.call_id != self._call_id or receipt.operation != self._operation:
            raise OpenAIDecompositionOrchestrationError(
                f"{self._operation} returned an unexpected provider identity"
            )
        if not isinstance(result, Mapping):
            raise OpenAIDecompositionOrchestrationError(
                f"{self._operation} output is not an object"
            )
        return dict(result)

    def _marker_payload(self, expected_input: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "task_id": self._task_id,
            "call_id": self._call_id,
            "operation": self._operation,
            "model": self._config.model,
            "reasoning_effort": self._config.reasoning_effort,
            "input_sha256": hashlib.sha256(
                _canonical_json(expected_input)
            ).hexdigest(),
        }

    def _write_inflight_marker(self, expected_input: Mapping[str, Any]) -> None:
        expected = self._marker_payload(expected_input)
        content = _canonical_json(expected)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(self._marker_path, flags, 0o600)
        except FileExistsError:
            self._validate_inflight_marker(expected_input)
            raise OpenAIDecompositionInFlightUnknownError(
                f"{self._operation} already has an unresolved in-flight marker"
            ) from None
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise OpenAIDecompositionOrchestrationError(
                    "Provider in-flight marker is not a private regular file"
                )
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb", closefd=True) as handle:
                descriptor = -1
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_directory(self._marker_root)
        finally:
            if descriptor >= 0:
                os.close(descriptor)

    def _validate_inflight_marker(self, expected_input: Mapping[str, Any]) -> None:
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            descriptor = os.open(self._marker_path, flags)
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise OpenAIDecompositionOrchestrationError(
                    "Provider in-flight marker is not a private regular file"
                )
            with os.fdopen(descriptor, "rb", closefd=True) as handle:
                descriptor = -1
                content = handle.read()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise OpenAIDecompositionOrchestrationError(
                "Cannot read provider in-flight marker"
            ) from error
        finally:
            if "descriptor" in locals() and descriptor >= 0:
                os.close(descriptor)
        if (
            content != _canonical_json(payload)
            or payload != self._marker_payload(expected_input)
        ):
            raise OpenAIDecompositionOrchestrationError(
                "Provider in-flight marker failed integrity verification"
            )

    def _remove_inflight_marker(self, expected_input: Mapping[str, Any]) -> None:
        if not self._inflight_marker_exists():
            return
        self._validate_inflight_marker(expected_input)
        self._marker_path.unlink()
        _fsync_directory(self._marker_root)

    def _inflight_marker_exists(self) -> bool:
        try:
            self._marker_path.lstat()
        except FileNotFoundError:
            return False
        except OSError as error:
            raise OpenAIDecompositionOrchestrationError(
                "Cannot inspect provider in-flight marker"
            ) from error
        return True


class _ResumableResearchIntentClient(_ResumableStageClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(operation="research_intent_extraction", **kwargs)

    def extract_research_intent(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._resume_or_call(
            expected_input=payload,
            invoke=lambda client: client.extract_research_intent(payload),
        )


class _ResumableQuestionGraphClient(_ResumableStageClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(operation="question_graph_composition", **kwargs)

    def compose_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        intent = payload.get("research_intent")
        candidates = payload.get("candidate_nodes")
        if not isinstance(intent, Mapping) or not isinstance(candidates, list):
            raise OpenAIDecompositionOrchestrationError(
                "QuestionGraph orchestration input is invalid"
            )
        expected = question_graph_provider_input_payload(intent, candidates)
        return self._resume_or_call(
            expected_input=expected,
            invoke=lambda client: client.compose_question_graph(payload),
        )


class _ResumableScientificReviewClient(_ResumableStageClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(operation="scientific_review", **kwargs)

    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        graph = payload.get("research_question_graph")
        if not isinstance(graph, Mapping):
            raise OpenAIDecompositionOrchestrationError(
                "ScientificReview orchestration input is invalid"
            )
        expected = scientific_review_provider_input_payload(graph)
        return self._resume_or_call(
            expected_input=expected,
            invoke=lambda client: client.review_question_graph(payload),
        )


def _validate_identity(task_id: str, attempt_label: str) -> None:
    if not _SAFE_TASK_ID.fullmatch(task_id):
        raise OpenAIDecompositionOrchestrationError("Invalid orchestration task_id")
    if not _SAFE_ATTEMPT_LABEL.fullmatch(attempt_label):
        raise OpenAIDecompositionOrchestrationError("Invalid orchestration attempt_label")


def _orchestration_id(
    *,
    request: DispatchRequest,
    dispatch: DispatchDecision,
    task_id: str,
    attempt_label: str,
    config: OpenAIProviderConfig,
    registry_fingerprint: str,
) -> str:
    payload = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "attempt_label": attempt_label,
        "raw_text": request.raw_text,
        "input_mode": request.input_mode.value,
        "context": request.context.value,
        "dispatch": dispatch.to_dict(),
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "max_output_tokens": config.max_output_tokens,
        "registry_sha256": registry_fingerprint,
    }
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()[:20]
    return f"decomposition_orchestration_{digest}"


def _stage_call_id(orchestration_id: str, stage: str) -> str:
    digest = hashlib.sha256(f"{orchestration_id}:{stage}".encode()).hexdigest()[:24]
    return f"provider_call_{digest}"


def _registry_fingerprint(registry_path: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(registry_path.glob("*.json"))
    if not files:
        raise PlaybookRegistryError("Playbook registry contains no JSON entries")
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _json_object(payload: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(_canonical_json(payload))
    if not isinstance(value, dict):
        raise OpenAIDecompositionOrchestrationError("Expected a JSON object")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class _FileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: BinaryIO | None = None

    def __enter__(self) -> Self:
        flags = os.O_RDWR | os.O_CREAT
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(self._path, flags, 0o600)
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise OpenAIDecompositionOrchestrationError(
                    "Orchestration lock is not a private regular file"
                )
            os.fchmod(descriptor, 0o600)
            self._handle = os.fdopen(descriptor, "r+b", closefd=True)
            descriptor = -1
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        except BaseException:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            if descriptor >= 0:
                os.close(descriptor)
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None
