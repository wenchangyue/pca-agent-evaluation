"""Crash-aware M4g Search-to-Citation execution over an injected transport."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactError,
    EvidenceArtifactReference,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.citation_models import CitationVerificationManifest
from pca_research_agent.evidence.citations import (
    CitationVerificationError,
    PubMedCitationVerifier,
)
from pca_research_agent.evidence.models import (
    EvidenceManifestStatus,
    EvidenceSearchManifest,
    QuestionBoundPubMedSearchRequest,
)
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptBundle,
    EvidenceNetworkAttemptContext,
    EvidenceNetworkAttemptEventType,
    EvidenceNetworkAttemptStore,
    EvidenceNetworkOperationKind,
    EvidenceNetworkTerminalClass,
)
from pca_research_agent.evidence.network_release import (
    EvidenceNetworkReleaseBundle,
    EvidenceNetworkReleaseError,
    EvidenceNetworkReleaseStore,
    compute_task_lock_budget_diagnostic_seconds,
)
from pca_research_agent.evidence.network_transport import (
    EvidenceNetworkTransportError,
    GlobalNCBIHTTPClient,
)
from pca_research_agent.evidence.provenance import (
    evidence_execution_request_sha256,
    pubmed_citation_execution_request,
)
from pca_research_agent.evidence.pubmed import (
    MAX_EFETCH_BYTES,
    TOOL_NAME,
    EvidenceConfigurationError,
    EvidenceTransportError,
    PubMedEUtilitiesAdapter,
)
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationBundle,
    QuerySemanticValidationError,
    QuerySemanticValidationMode,
    QuerySemanticValidationStatus,
    QuerySemanticValidationStore,
    audit_persisted_search_query_semantics,
    query_semantic_failure_code,
)


class EvidenceNetworkExecutionError(RuntimeError):
    """Raised when the M4g authority or execution state cannot be trusted."""


class EvidenceNetworkAdvanceState(StrEnum):
    TERMINAL = "TERMINAL"
    NETWORK_OUTCOME_UNKNOWN = "NETWORK_OUTCOME_UNKNOWN"


@dataclass(frozen=True, slots=True)
class EvidenceNetworkExecutionResult:
    state: str
    attempt: EvidenceNetworkAttemptBundle


class EvidenceNetworkExecutor:
    """Advance one approved attempt until terminal or an ambiguous network boundary."""

    def __init__(
        self,
        *,
        runs_root: Path,
        adapter: PubMedEUtilitiesAdapter,
        now: Callable[[], str] | None = None,
        fault_hook: Callable[[str], None] | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._adapter = adapter
        self._transport = adapter.injected_client
        self._now = now or (lambda: datetime.now(UTC).isoformat())
        self._fault_hook = fault_hook or (lambda _boundary: None)
        self._attempts = EvidenceNetworkAttemptStore(self._root)
        self._artifacts = EvidenceArtifactStore(self._root)
        self._initial_request_count = (
            self._transport.request_count
            if isinstance(self._transport, GlobalNCBIHTTPClient)
            else 0
        )
        self._published_request_count = 0

    def advance(
        self,
        *,
        release_bundle: EvidenceNetworkReleaseBundle,
        context: EvidenceNetworkAttemptContext,
    ) -> EvidenceNetworkExecutionResult:
        """Advance deterministically without ever deciding to repeat an unknown request."""

        self._verify_authority(release_bundle=release_bundle, context=context)
        attempt = self._attempts.start(context)
        self._fault_hook("ATTEMPT_CONTEXT_BOUND")
        while True:
            if attempt.terminal is not None:
                return EvidenceNetworkExecutionResult(
                    state=EvidenceNetworkAdvanceState.TERMINAL,
                    attempt=attempt,
                )
            if not attempt.events:
                raise EvidenceNetworkExecutionError("Attempt journal is unexpectedly empty")
            head = attempt.events[-1]
            try:
                if head.event_type is EvidenceNetworkAttemptEventType.ATTEMPT_STARTED:
                    self._execute_search(
                        release_bundle=release_bundle,
                        attempt=attempt,
                        generation=1,
                    )
                elif head.event_type is (
                    EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED
                ):
                    if head.operation_kind is EvidenceNetworkOperationKind.SEARCH:
                        self._execute_search(
                            release_bundle=release_bundle,
                            attempt=attempt,
                            generation=_required_generation(head.generation),
                        )
                    elif head.operation_kind is EvidenceNetworkOperationKind.CITATION:
                        search = self._bound_search(attempt)
                        self._execute_citation(
                            search=search,
                            attempt=attempt,
                            generation=_required_generation(head.generation),
                        )
                    else:
                        raise EvidenceNetworkExecutionError(
                            "Recovery event lacks an operation kind"
                        )
                elif head.event_type is (EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED):
                    search = self._expected_search(
                        context=context,
                        generation=_required_generation(head.generation),
                    )
                    if search is None:
                        return EvidenceNetworkExecutionResult(
                            state=EvidenceNetworkAdvanceState.NETWORK_OUTCOME_UNKNOWN,
                            attempt=attempt,
                        )
                    self._bind_search(
                        attempt=attempt,
                        search=search,
                        generation=_required_generation(head.generation),
                        request_sha256=_required_hash(
                            head.operation_request_sha256,
                            "Search request",
                        ),
                    )
                elif head.event_type is (EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND):
                    search = self._bound_search(attempt)
                    if context.schema_version == "0.2.0":
                        self._bind_query_semantics(
                            search=search,
                            attempt=attempt,
                        )
                    else:
                        self._route_after_search(search=search, attempt=attempt)
                elif head.event_type is (
                    EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND
                ):
                    search = self._bound_search(attempt)
                    semantic = self._bound_query_semantics(attempt)
                    self._route_after_semantics(
                        search=search,
                        semantic=semantic,
                        attempt=attempt,
                        release_bundle=release_bundle,
                    )
                elif head.event_type is (EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED):
                    search = self._bound_search(attempt)
                    citation = self._expected_citation(
                        search=search,
                        context=context,
                        generation=_required_generation(head.generation),
                    )
                    if citation is None:
                        return EvidenceNetworkExecutionResult(
                            state=EvidenceNetworkAdvanceState.NETWORK_OUTCOME_UNKNOWN,
                            attempt=attempt,
                        )
                    self._bind_citation(
                        attempt=attempt,
                        citation=citation,
                        generation=_required_generation(head.generation),
                        request_sha256=_required_hash(
                            head.operation_request_sha256,
                            "Citation request",
                        ),
                    )
                elif head.event_type is (EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND):
                    self._complete_citation(attempt=attempt)
                elif head.event_type is (EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED):
                    attempt = self._publish_completed_terminal(
                        attempt,
                        release_bundle=release_bundle,
                    )
                elif head.event_type is EvidenceNetworkAttemptEventType.ATTEMPT_FAILED:
                    attempt = self._publish_failed_terminal(attempt)
                else:
                    raise EvidenceNetworkExecutionError("Attempt journal head cannot be advanced")
            except _KNOWN_OPERATION_FAILURES as error:
                attempt = self._fail_attempt(attempt=attempt, error=error)
            attempt = self._attempts.load(
                task_id=context.task_id,
                attempt_id=context.attempt_id,
            )

    def _verify_authority(
        self,
        *,
        release_bundle: EvidenceNetworkReleaseBundle,
        context: EvidenceNetworkAttemptContext,
    ) -> None:
        release = release_bundle.release
        try:
            persisted = EvidenceNetworkReleaseStore(self._root).load(
                task_id=release.task_id,
                release_id=release.release_id,
            )
        except EvidenceNetworkReleaseError as error:
            raise EvidenceNetworkExecutionError(
                "Execution release failed deep verification"
            ) from error
        if persisted != release_bundle or release.release_status != ("READY_FOR_NETWORK_EXECUTION"):
            raise EvidenceNetworkExecutionError("Execution release is not current and ready")
        if (
            context.task_id != release.task_id
            or context.control_session_id != release.control_session_id
            or context.evidence_entry_bundle_id != release.evidence_entry_bundle_id
            or context.decision_id != release.decision_id
            or context.execution_release_id != release.release_id
            or context.execution_release_sha256 != release.release_sha256
            or context.execution_release_artifact != release_bundle.release_artifact
            or context.execution_request_sha256 != release.execution_request_sha256
        ):
            raise EvidenceNetworkExecutionError(
                "Attempt context differs from the execution release"
            )
        expected_context_version = (
            "0.2.0" if release.schema_version in {"0.2.0", "0.3.0"} else "0.1.0"
        )
        if context.schema_version != expected_context_version:
            raise EvidenceNetworkExecutionError(
                "Attempt journal version differs from the execution release"
            )
        if release.schema_version in {"0.2.0", "0.3.0"} and (
            not isinstance(release.query_semantic_contract, dict)
            or release.query_semantic_contract.get("compile_status") != "SUPPORTED"
        ):
            raise EvidenceNetworkExecutionError(
                "Execution release lacks a supported query semantic contract"
            )
        if release.schema_version == "0.3.0":
            policy = release.result_set_policy
            if (
                not isinstance(policy, dict)
                or policy.get("on_exceed") != "STOP_BEFORE_CITATION"
                or policy.get("silent_truncation_allowed") is not False
                or type(policy.get("maximum_unbounded_total_count")) is not int
            ):
                raise EvidenceNetworkExecutionError(
                    "Execution release lacks a closed result-set policy"
                )
        policy = release.network_policy
        expected_task_lock_budget_diagnostic = compute_task_lock_budget_diagnostic_seconds(
            request_timeout_seconds=self._adapter.timeout_seconds,
            max_attempts_per_endpoint=self._adapter.max_attempts,
            global_minimum_interval_seconds=0.34,
        )
        if (
            policy.get("https_hostname_allowlist") != ["eutils.ncbi.nlm.nih.gov"]
            or policy.get("operations") != ["PUBMED_ESEARCH", "PUBMED_ESUMMARY", "PUBMED_EFETCH"]
            or policy.get("follow_redirects") is not False
            or policy.get("global_minimum_interval_seconds") != 0.34
            or policy.get("request_timeout_seconds") != self._adapter.timeout_seconds
            or policy.get("max_attempts_per_endpoint") != self._adapter.max_attempts
            or policy.get("task_lock_budget_diagnostic_seconds")
            != expected_task_lock_budget_diagnostic
            or policy.get("max_efetch_bytes") != MAX_EFETCH_BYTES
            or self._adapter.enforce_rate_limit is not False
            or not isinstance(self._transport, GlobalNCBIHTTPClient)
            or release.credential_preflight.get("contact_email_configured")
            is not self._adapter.contact_email_supplied
            or release.credential_preflight.get("api_key_configured")
            is not self._adapter.api_key_used
        ):
            raise EvidenceNetworkExecutionError(
                "Injected adapter differs from the closed network policy"
            )
        try:
            QuestionBoundPubMedSearchRequest(**release.question_bound_pubmed_search_request)
        except (TypeError, ValueError) as error:
            raise EvidenceNetworkExecutionError(
                "Release contains an invalid question-bound Search request"
            ) from error

    def _execute_search(
        self,
        *,
        release_bundle: EvidenceNetworkReleaseBundle,
        attempt: EvidenceNetworkAttemptBundle,
        generation: int,
    ) -> None:
        release = release_bundle.release
        request_hash = release.execution_request_sha256
        self._attempts.append_event(
            context=attempt.context,
            event_type=EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
            occurred_at_utc=self._now(),
            operation_kind=EvidenceNetworkOperationKind.SEARCH,
            generation=generation,
            operation_request_sha256=request_hash,
        )
        self._fault_hook("SEARCH_REQUEST_STARTED")
        request = QuestionBoundPubMedSearchRequest(**release.question_bound_pubmed_search_request)
        before = self._transport_request_count()
        search = self._adapter.search(
            request,
            artifact_store=self._artifacts,
            task_id=release.task_id,
            coordinator_binding=_coordinator_binding(
                attempt=attempt,
                operation=EvidenceNetworkOperationKind.SEARCH,
                generation=generation,
            ),
        )
        if self._transport_request_count() - before != search.request_count:
            raise EvidenceNetworkExecutionError(
                "Search manifest request count differs from the global transport"
            )
        self._fault_hook("SEARCH_RESULT_PUBLISHED")
        self._bind_search(
            attempt=attempt,
            search=search,
            generation=generation,
            request_sha256=request_hash,
        )
        self._published_request_count += search.request_count

    def _bind_search(
        self,
        *,
        attempt: EvidenceNetworkAttemptBundle,
        search: EvidenceSearchManifest,
        generation: int,
        request_sha256: str,
    ) -> None:
        reference = self._artifacts.evidence_manifest_reference(search)
        self._attempts.append_event(
            context=attempt.context,
            event_type=EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
            occurred_at_utc=self._now(),
            operation_kind=EvidenceNetworkOperationKind.SEARCH,
            generation=generation,
            operation_request_sha256=request_sha256,
            result_artifact=_reference_dict(reference),
        )
        self._fault_hook("SEARCH_RESULT_BOUND")

    def _route_after_search(
        self,
        *,
        search: EvidenceSearchManifest,
        attempt: EvidenceNetworkAttemptBundle,
    ) -> None:
        if search.status is not EvidenceManifestStatus.COMPLETE:
            self._complete_search_only(
                attempt=attempt,
                terminal_class=EvidenceNetworkTerminalClass.SEARCH_VALIDATION_BLOCKED,
            )
            return
        if search.returned_count == 0:
            self._complete_search_only(
                attempt=attempt,
                terminal_class=EvidenceNetworkTerminalClass.SEARCH_COMPLETE_NO_RESULTS,
            )
            return
        self._execute_citation(search=search, attempt=attempt, generation=1)

    def _bind_query_semantics(
        self,
        *,
        search: EvidenceSearchManifest,
        attempt: EvidenceNetworkAttemptBundle,
    ) -> None:
        search_events = tuple(
            event
            for event in attempt.events
            if event.event_type is EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND
        )
        if len(search_events) != 1:
            raise EvidenceNetworkExecutionError(
                "Semantic validation requires one Search result event"
            )
        search_event = search_events[0]
        generation = _required_generation(search_event.generation)
        semantic = audit_persisted_search_query_semantics(
            runs_root=self._root,
            task_id=attempt.context.task_id,
            attempt_id=attempt.context.attempt_id,
            generation=generation,
            validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        )
        self._fault_hook("QUERY_SEMANTIC_REPORT_PUBLISHED")
        self._attempts.append_event(
            context=attempt.context,
            event_type=(EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND),
            occurred_at_utc=self._now(),
            operation_kind=EvidenceNetworkOperationKind.SEARCH,
            generation=generation,
            operation_request_sha256=_required_hash(
                search_event.operation_request_sha256,
                "Search request",
            ),
            query_semantic_validation_artifact=dict(semantic.report_artifact),
        )
        self._fault_hook("QUERY_SEMANTIC_VALIDATION_BOUND")

    def _route_after_semantics(
        self,
        *,
        search: EvidenceSearchManifest,
        semantic: QuerySemanticValidationBundle,
        attempt: EvidenceNetworkAttemptBundle,
        release_bundle: EvidenceNetworkReleaseBundle,
    ) -> None:
        if semantic.report.status is not QuerySemanticValidationStatus.PASS:
            self._complete_search_only(
                attempt=attempt,
                terminal_class=(EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED),
            )
            return
        if self._result_set_limit_exceeded(
            search=search,
            release_bundle=release_bundle,
        ):
            self._complete_search_only(
                attempt=attempt,
                terminal_class=(EvidenceNetworkTerminalClass.SEARCH_RESULT_SET_LIMIT_BLOCKED),
            )
            return
        self._route_after_search(search=search, attempt=attempt)

    def _execute_citation(
        self,
        *,
        search: EvidenceSearchManifest,
        attempt: EvidenceNetworkAttemptBundle,
        generation: int,
    ) -> None:
        request_hash = _citation_request_sha256(search)
        self._attempts.append_event(
            context=attempt.context,
            event_type=EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
            occurred_at_utc=self._now(),
            operation_kind=EvidenceNetworkOperationKind.CITATION,
            generation=generation,
            operation_request_sha256=request_hash,
        )
        self._fault_hook("CITATION_REQUEST_STARTED")
        before = self._transport_request_count()
        citation = PubMedCitationVerifier(self._adapter).verify(
            search,
            artifact_store=self._artifacts,
            coordinator_binding=_coordinator_binding(
                attempt=attempt,
                operation=EvidenceNetworkOperationKind.CITATION,
                generation=generation,
            ),
        )
        if self._transport_request_count() - before != citation.request_count:
            raise EvidenceNetworkExecutionError(
                "Citation manifest request count differs from the global transport"
            )
        self._fault_hook("CITATION_RESULT_PUBLISHED")
        self._bind_citation(
            attempt=attempt,
            citation=citation,
            generation=generation,
            request_sha256=request_hash,
        )
        self._published_request_count += citation.request_count

    def _bind_citation(
        self,
        *,
        attempt: EvidenceNetworkAttemptBundle,
        citation: CitationVerificationManifest,
        generation: int,
        request_sha256: str,
    ) -> None:
        reference = self._artifacts.citation_manifest_reference(citation)
        self._attempts.append_event(
            context=attempt.context,
            event_type=EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND,
            occurred_at_utc=self._now(),
            operation_kind=EvidenceNetworkOperationKind.CITATION,
            generation=generation,
            operation_request_sha256=request_sha256,
            result_artifact=_reference_dict(reference),
        )
        self._fault_hook("CITATION_RESULT_BOUND")

    def _complete_search_only(
        self,
        *,
        attempt: EvidenceNetworkAttemptBundle,
        terminal_class: EvidenceNetworkTerminalClass,
    ) -> None:
        search = self._bound_search(attempt)
        self._attempts.append_event(
            context=attempt.context,
            event_type=EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
            occurred_at_utc=self._now(),
        )
        self._fault_hook("ATTEMPT_COMPLETED")
        loaded = self._attempts.load(
            task_id=attempt.context.task_id,
            attempt_id=attempt.context.attempt_id,
        )
        terminal = self._attempts.publish_terminal(
            context=attempt.context,
            terminal_class=terminal_class,
            completed_at_utc=_terminal_completed_at(loaded, self._now),
            search_manifest_artifact=_reference_dict(
                self._artifacts.evidence_manifest_reference(search)
            ),
            search_status=search.status.value,
            request_count=search.request_count,
            network_generations=_network_generations(loaded),
            **_semantic_terminal_arguments(loaded, self._bound_query_semantics),
        )
        _assert_request_count(terminal, search.request_count)
        self._fault_hook("TERMINAL_PUBLISHED")

    def _complete_citation(self, *, attempt: EvidenceNetworkAttemptBundle) -> None:
        self._attempts.append_event(
            context=attempt.context,
            event_type=EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
            occurred_at_utc=self._now(),
        )
        self._fault_hook("ATTEMPT_COMPLETED")

    def _publish_completed_terminal(
        self,
        attempt: EvidenceNetworkAttemptBundle,
        *,
        release_bundle: EvidenceNetworkReleaseBundle,
    ) -> EvidenceNetworkAttemptBundle:
        search = self._bound_search(attempt)
        search_reference = self._artifacts.evidence_manifest_reference(search)
        semantic = (
            self._bound_query_semantics(attempt)
            if attempt.context.schema_version == "0.2.0"
            else None
        )
        if (
            semantic is not None
            and semantic.report.status is not QuerySemanticValidationStatus.PASS
        ):
            terminal_class = EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED
            citation = None
        elif self._result_set_limit_exceeded(
            search=search,
            release_bundle=release_bundle,
        ):
            terminal_class = EvidenceNetworkTerminalClass.SEARCH_RESULT_SET_LIMIT_BLOCKED
            citation = None
        elif search.status is not EvidenceManifestStatus.COMPLETE:
            terminal_class = EvidenceNetworkTerminalClass.SEARCH_VALIDATION_BLOCKED
            citation = None
        elif search.returned_count == 0:
            terminal_class = EvidenceNetworkTerminalClass.SEARCH_COMPLETE_NO_RESULTS
            citation = None
        else:
            terminal_class = EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
            citation = self._bound_citation(attempt, search=search)
        terminal = self._attempts.publish_terminal(
            context=attempt.context,
            terminal_class=terminal_class,
            completed_at_utc=_terminal_completed_at(attempt, self._now),
            search_manifest_artifact=_reference_dict(search_reference),
            citation_manifest_artifact=(
                _reference_dict(self._artifacts.citation_manifest_reference(citation))
                if citation is not None
                else None
            ),
            search_status=search.status.value,
            citation_status=(citation.status.value if citation is not None else None),
            request_count=(
                search.request_count + (citation.request_count if citation is not None else 0)
            ),
            network_generations=_network_generations(attempt),
            **_semantic_terminal_arguments(attempt, self._bound_query_semantics),
        )
        _assert_request_count(
            terminal,
            search.request_count + (citation.request_count if citation is not None else 0),
        )
        self._fault_hook("TERMINAL_PUBLISHED")
        return terminal

    @staticmethod
    def _result_set_limit_exceeded(
        *,
        search: EvidenceSearchManifest,
        release_bundle: EvidenceNetworkReleaseBundle,
    ) -> bool:
        policy = release_bundle.release.result_set_policy
        if policy is None:
            return False
        maximum = policy.get("maximum_unbounded_total_count")
        if type(maximum) is not int:
            raise EvidenceNetworkExecutionError("Execution release result-set limit is invalid")
        return search.total_count > maximum

    def _publish_failed_terminal(
        self,
        attempt: EvidenceNetworkAttemptBundle,
    ) -> EvidenceNetworkAttemptBundle:
        head = attempt.events[-1]
        search = self._bound_search_if_present(attempt)
        citation = (
            self._bound_citation_if_present(attempt, search=search) if search is not None else None
        )
        persisted_request_count = (search.request_count if search is not None else 0) + (
            citation.request_count if citation is not None else 0
        )
        unresolved_request_count = self._observed_request_count() - self._published_request_count
        if unresolved_request_count < 0:
            raise EvidenceNetworkExecutionError(
                "Published request count exceeds the observed global transport count"
            )
        return self._attempts.publish_terminal(
            context=attempt.context,
            terminal_class=EvidenceNetworkTerminalClass.ATTEMPT_FAILED,
            completed_at_utc=self._now(),
            search_manifest_artifact=(
                _reference_dict(self._artifacts.evidence_manifest_reference(search))
                if search is not None
                else None
            ),
            citation_manifest_artifact=(
                _reference_dict(self._artifacts.citation_manifest_reference(citation))
                if citation is not None
                else None
            ),
            search_status=(search.status.value if search is not None else None),
            citation_status=(citation.status.value if citation is not None else None),
            request_count=persisted_request_count + unresolved_request_count,
            network_generations=_network_generations(attempt),
            normalized_failure_code=head.normalized_failure_code,
            **_semantic_terminal_arguments(attempt, self._bound_query_semantics),
        )

    def _fail_attempt(
        self,
        *,
        attempt: EvidenceNetworkAttemptBundle,
        error: Exception,
    ) -> EvidenceNetworkAttemptBundle:
        code = _failure_code(error)
        self._attempts.append_event(
            context=attempt.context,
            event_type=EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
            occurred_at_utc=self._now(),
            normalized_failure_code=code,
        )
        loaded = self._attempts.load(
            task_id=attempt.context.task_id,
            attempt_id=attempt.context.attempt_id,
        )
        terminal = self._publish_failed_terminal(loaded)
        self._fault_hook("TERMINAL_PUBLISHED")
        return terminal

    def _expected_search(
        self,
        *,
        context: EvidenceNetworkAttemptContext,
        generation: int,
    ) -> EvidenceSearchManifest | None:
        identity = {
            "task_id": context.task_id,
            "evidence_network_attempt_id": context.attempt_id,
            "generation": generation,
            "operation_kind": "SEARCH",
            "execution_request_sha256": context.execution_request_sha256,
        }
        manifest_id = (
            "evidence_"
            + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        )
        target = self._root / context.task_id / "evidence" / manifest_id
        if not _path_entry_exists(target):
            return None
        return self._artifacts.load_evidence_manifest(
            task_id=context.task_id,
            manifest_id=manifest_id,
        )

    def _expected_citation(
        self,
        *,
        search: EvidenceSearchManifest,
        context: EvidenceNetworkAttemptContext,
        generation: int,
    ) -> CitationVerificationManifest | None:
        search_reference = self._artifacts.evidence_manifest_reference(search)
        identity = {
            "task_id": context.task_id,
            "evidence_network_attempt_id": context.attempt_id,
            "generation": generation,
            "operation_kind": "CITATION",
            "search_manifest_sha256": search_reference.sha256,
        }
        verification_id = (
            "citation_"
            + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        )
        target = (
            self._root
            / context.task_id
            / "evidence"
            / search.manifest_id
            / "citation_verification"
            / verification_id
        )
        if not _path_entry_exists(target):
            return None
        return self._artifacts.load_citation_manifest(
            task_id=context.task_id,
            evidence_manifest_id=search.manifest_id,
            verification_id=verification_id,
        )

    def _bound_search(
        self,
        attempt: EvidenceNetworkAttemptBundle,
    ) -> EvidenceSearchManifest:
        events = [
            event
            for event in attempt.events
            if event.event_type is EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND
        ]
        if len(events) != 1 or events[0].result_artifact is None:
            raise EvidenceNetworkExecutionError("Attempt does not bind exactly one Search result")
        artifact = events[0].result_artifact
        manifest_id = Path(str(artifact["relative_path"])).parent.name
        search = self._artifacts.load_evidence_manifest(
            task_id=attempt.context.task_id,
            manifest_id=manifest_id,
        )
        if _reference_dict(self._artifacts.evidence_manifest_reference(search)) != artifact:
            raise EvidenceNetworkExecutionError("Bound Search Artifact drifted")
        return search

    def _bound_citation(
        self,
        attempt: EvidenceNetworkAttemptBundle,
        *,
        search: EvidenceSearchManifest,
    ) -> CitationVerificationManifest:
        events = [
            event
            for event in attempt.events
            if event.event_type is EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND
        ]
        if len(events) != 1 or events[0].result_artifact is None:
            raise EvidenceNetworkExecutionError("Attempt does not bind exactly one Citation result")
        artifact = events[0].result_artifact
        verification_id = Path(str(artifact["relative_path"])).parent.name
        citation = self._artifacts.load_citation_manifest(
            task_id=attempt.context.task_id,
            evidence_manifest_id=search.manifest_id,
            verification_id=verification_id,
        )
        if _reference_dict(self._artifacts.citation_manifest_reference(citation)) != artifact:
            raise EvidenceNetworkExecutionError("Bound Citation Artifact drifted")
        return citation

    def _bound_query_semantics(
        self,
        attempt: EvidenceNetworkAttemptBundle,
    ) -> QuerySemanticValidationBundle:
        events = tuple(
            event
            for event in attempt.events
            if event.event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND
        )
        if len(events) != 1 or events[0].query_semantic_validation_artifact is None:
            raise EvidenceNetworkExecutionError(
                "Attempt does not bind exactly one query semantic report"
            )
        artifact = events[0].query_semantic_validation_artifact
        validation_id = Path(str(artifact["relative_path"])).parent.name
        bundle = QuerySemanticValidationStore(self._root).load(
            task_id=attempt.context.task_id,
            validation_id=validation_id,
        )
        if dict(bundle.report_artifact) != artifact:
            raise EvidenceNetworkExecutionError("Bound query semantic report Artifact drifted")
        return bundle

    def _bound_search_if_present(
        self,
        attempt: EvidenceNetworkAttemptBundle,
    ) -> EvidenceSearchManifest | None:
        count = sum(
            event.event_type is EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND
            for event in attempt.events
        )
        if count == 0:
            return None
        return self._bound_search(attempt)

    def _bound_citation_if_present(
        self,
        attempt: EvidenceNetworkAttemptBundle,
        *,
        search: EvidenceSearchManifest,
    ) -> CitationVerificationManifest | None:
        count = sum(
            event.event_type is EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND
            for event in attempt.events
        )
        if count == 0:
            return None
        return self._bound_citation(attempt, search=search)

    def _observed_request_count(self) -> int:
        if not isinstance(self._transport, GlobalNCBIHTTPClient):
            raise EvidenceNetworkExecutionError("M4g global transport is missing")
        return self._transport.request_count - self._initial_request_count

    def _transport_request_count(self) -> int:
        if not isinstance(self._transport, GlobalNCBIHTTPClient):
            raise EvidenceNetworkExecutionError("M4g global transport is missing")
        return self._transport.request_count


@contextmanager
def managed_pubmed_adapter(
    *,
    runs_root: Path,
    release_bundle: EvidenceNetworkReleaseBundle,
) -> Iterator[PubMedEUtilitiesAdapter]:
    """Construct the only live M4g adapter with redirects disabled."""

    policy = release_bundle.release.network_policy
    client = httpx.Client(
        headers={"User-Agent": f"{TOOL_NAME}/m4g"},
        follow_redirects=False,
    )
    try:
        transport = GlobalNCBIHTTPClient(
            runs_root=runs_root,
            client=client,
            minimum_interval_seconds=float(policy["global_minimum_interval_seconds"]),
        )
        yield PubMedEUtilitiesAdapter(
            email=os.getenv("NCBI_EMAIL", ""),
            api_key=os.getenv("NCBI_API_KEY", ""),
            client=transport,
            timeout_seconds=float(policy["request_timeout_seconds"]),
            max_attempts=int(policy["max_attempts_per_endpoint"]),
            enforce_rate_limit=False,
        )
    finally:
        client.close()


_KNOWN_OPERATION_FAILURES = (
    EvidenceArtifactError,
    CitationVerificationError,
    EvidenceConfigurationError,
    EvidenceNetworkTransportError,
    EvidenceTransportError,
    QuerySemanticValidationError,
    ValueError,
)


def _coordinator_binding(
    *,
    attempt: EvidenceNetworkAttemptBundle,
    operation: EvidenceNetworkOperationKind,
    generation: int,
) -> dict[str, Any]:
    context = attempt.context
    return {
        "control_session_id": context.control_session_id,
        "source_control_action_intent_event_id": (context.source_action_intent_event_id),
        "source_control_action_key_sha256": context.source_action_key_sha256,
        "evidence_entry_bundle_id": context.evidence_entry_bundle_id,
        "evidence_network_decision_id": context.decision_id,
        "evidence_execution_release_sha256": context.execution_release_sha256,
        "evidence_network_attempt_id": context.attempt_id,
        "operation_kind": operation.value,
        "generation": generation,
        "attempt_context_artifact": attempt.context_artifact,
    }


def _citation_request_sha256(search: EvidenceSearchManifest) -> str:
    request = pubmed_citation_execution_request(
        task_id=search.task_id or "",
        evidence_manifest_id=search.manifest_id,
        pmids=tuple(record.pmid for record in search.records),
    )
    return evidence_execution_request_sha256(request)


def _reference_dict(reference: EvidenceArtifactReference) -> dict[str, Any]:
    return {
        "artifact_type": reference.artifact_type,
        "relative_path": reference.relative_path,
        "sha256": reference.sha256,
        "byte_size": reference.byte_size,
        "media_type": reference.media_type,
    }


def _network_generations(
    attempt: EvidenceNetworkAttemptBundle,
) -> dict[str, int]:
    generations: dict[str, int] = {}
    for event in attempt.events:
        if (
            event.event_type
            in {
                EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
                EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
            }
            and event.operation_kind is not None
            and event.generation is not None
        ):
            generations[event.operation_kind.value] = max(
                generations.get(event.operation_kind.value, 0),
                event.generation,
            )
    return generations


def _semantic_terminal_arguments(
    attempt: EvidenceNetworkAttemptBundle,
    loader: Callable[[EvidenceNetworkAttemptBundle], QuerySemanticValidationBundle],
) -> dict[str, Any]:
    if attempt.context.schema_version == "0.1.0":
        return {}
    has_semantic_event = any(
        event.event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND
        for event in attempt.events
    )
    if not has_semantic_event:
        return {
            "query_semantic_validation_artifact": None,
            "query_semantic_status": None,
        }
    semantic = loader(attempt)
    return {
        "query_semantic_validation_artifact": dict(semantic.report_artifact),
        "query_semantic_status": semantic.report.status.value,
    }


def _terminal_completed_at(
    attempt: EvidenceNetworkAttemptBundle,
    now: Callable[[], str],
) -> str:
    if attempt.context.schema_version == "0.2.0" and attempt.events:
        return attempt.events[-1].occurred_at_utc
    return now()


def _required_generation(value: int | None) -> int:
    if value is None or value < 1:
        raise EvidenceNetworkExecutionError("Journal generation is invalid")
    return value


def _required_hash(value: str | None, label: str) -> str:
    if value is None:
        raise EvidenceNetworkExecutionError(f"{label} hash is missing")
    return value


def _path_entry_exists(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _failure_code(error: Exception) -> str:
    if isinstance(error, QuerySemanticValidationError):
        return query_semantic_failure_code(error)
    if isinstance(error, EvidenceTransportError | EvidenceNetworkTransportError):
        return "EVIDENCE_NETWORK_TRANSPORT_FAILED"
    if isinstance(error, CitationVerificationError):
        return "CITATION_VERIFICATION_FAILED"
    if isinstance(error, EvidenceArtifactError):
        return "EVIDENCE_ARTIFACT_VALIDATION_FAILED"
    if isinstance(error, EvidenceConfigurationError):
        return "EVIDENCE_NETWORK_CONFIGURATION_FAILED"
    return "EVIDENCE_NETWORK_EXECUTION_FAILED"


def _assert_request_count(
    terminal: EvidenceNetworkAttemptBundle,
    observed: int,
) -> None:
    if terminal.terminal is None or terminal.terminal.request_count != observed:
        raise EvidenceNetworkExecutionError("Terminal request count drifted")
