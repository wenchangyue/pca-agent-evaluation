"""Deep verification of the exact managed source for a Relevance entry."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pca_research_agent.coordinator.models import (
    ControlAction,
    ControlEvent,
    ControlEventKind,
    ControlState,
)
from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
    control_event_sha256,
)
from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactError,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.citation_models import (
    CitationVerificationManifest,
    CitationVerificationStatus,
)
from pca_research_agent.evidence.entry_store import (
    EvidenceEntryBundle,
    EvidenceEntryBundleStore,
    EvidenceEntryBundleStoreError,
)
from pca_research_agent.evidence.models import (
    EvidenceManifestStatus,
    EvidenceSearchManifest,
)
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptBundle,
    EvidenceNetworkAttemptError,
    EvidenceNetworkAttemptEventType,
    EvidenceNetworkAttemptStore,
    EvidenceNetworkTerminalClass,
)
from pca_research_agent.evidence.network_decision import (
    EvidenceNetworkDecisionAction,
    EvidenceNetworkDecisionBundle,
    EvidenceNetworkDecisionError,
    EvidenceNetworkDecisionStore,
)
from pca_research_agent.evidence.network_release import (
    EvidenceNetworkReleaseBundle,
    EvidenceNetworkReleaseError,
    EvidenceNetworkReleaseStore,
)
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationBundle,
    QuerySemanticValidationError,
    QuerySemanticValidationMode,
    QuerySemanticValidationStatus,
    require_prospective_query_semantic_pass,
)

_REQUIRED_BOUND_SUFFIX = (
    ControlAction.DECOMPOSE,
    ControlAction.AUTHOR_EVIDENCE_ENTRY,
    ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
    ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
)


class RelevanceEntrySourceError(RuntimeError):
    """Raised when an M4h source is not eligible for managed Relevance."""


@dataclass(frozen=True, slots=True)
class VerifiedRelevanceEntrySource:
    """One fully verified, read-only M4h source projection."""

    control_state: ControlState
    control_session_artifact: dict[str, Any]
    control_head_event_sha256: str
    evidence_entry: EvidenceEntryBundle
    network_decision: EvidenceNetworkDecisionBundle
    network_release: EvidenceNetworkReleaseBundle
    network_attempt: EvidenceNetworkAttemptBundle
    search_manifest: EvidenceSearchManifest
    search_manifest_artifact: dict[str, Any]
    query_semantic_validation: QuerySemanticValidationBundle
    citation_manifest: CitationVerificationManifest
    citation_manifest_artifact: dict[str, Any]
    research_question_graph_artifact: dict[str, Any]
    research_question_node: dict[str, Any]
    research_question: str

    def source_artifacts(self) -> dict[str, dict[str, Any]]:
        """Return the exact pre-snapshot Artifact set for an M4i entry."""

        terminal = self.network_attempt.terminal
        terminal_artifact = self.network_attempt.terminal_artifact
        if terminal is None or terminal_artifact is None:  # pragma: no cover
            raise RelevanceEntrySourceError("Verified source lost its terminal")
        return {
            "control_session": dict(self.control_session_artifact),
            "evidence_entry_index": dict(self.evidence_entry.artifact_index_artifact),
            "network_decision": dict(self.network_decision.decision_artifact),
            "network_release": dict(self.network_release.release_artifact),
            "network_attempt_context": dict(self.network_attempt.context_artifact),
            "network_terminal": dict(terminal_artifact),
            "search_manifest": dict(self.search_manifest_artifact),
            "query_semantic_report": dict(self.query_semantic_validation.report_artifact),
            "citation_manifest": dict(self.citation_manifest_artifact),
            "research_question_graph": dict(self.research_question_graph_artifact),
        }


def verify_relevance_entry_source(
    *,
    runs_root: Path,
    task_id: str,
    allow_pending_prepare: bool = False,
) -> VerifiedRelevanceEntrySource:
    """Deep-verify one current prospective M4h terminal without writing state."""

    root = runs_root.expanduser().resolve()
    try:
        return _verify_relevance_entry_source(
            root=root,
            task_id=task_id,
            allow_pending_prepare=allow_pending_prepare,
        )
    except RelevanceEntrySourceError:
        raise
    except (
        EvidenceArtifactError,
        EvidenceEntryBundleStoreError,
        EvidenceNetworkAttemptError,
        EvidenceNetworkDecisionError,
        EvidenceNetworkReleaseError,
        QuerySemanticValidationError,
        ResearchTaskControlStoreError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        raise RelevanceEntrySourceError(
            "Managed Relevance source failed deep verification"
        ) from error


def _verify_relevance_entry_source(
    *,
    root: Path,
    task_id: str,
    allow_pending_prepare: bool,
) -> VerifiedRelevanceEntrySource:
    control = ResearchTaskControlStore(root)
    state = control.state(task_id)
    if state.pending_action_intent is not None:
        pending = state.pending_action_intent
        if (
            not allow_pending_prepare
            or pending.schema_version != "7.0.0"
            or pending.action_type is not ControlAction.PREPARE_RELEVANCE_ENTRY
            or len(state.events) < 2
            or state.latest_binding != state.events[-2]
        ):
            raise RelevanceEntrySourceError("Managed Relevance source has a pending control action")
        source_events = state.events[:-1]
        state = ControlState(
            session=state.session,
            events=source_events,
            control_revision=source_events[-1].control_revision,
            pending_action_intent=None,
            latest_binding=state.latest_binding,
        )
    intents, bindings, bound_actions = _bound_control_actions(state)
    if tuple(bound_actions[-len(_REQUIRED_BOUND_SUFFIX) :]) != (_REQUIRED_BOUND_SUFFIX):
        raise RelevanceEntrySourceError(
            "Managed Relevance requires the exact prospective M4h control route"
        )
    terminal_binding = bindings[ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION]
    if state.latest_binding != terminal_binding or state.events[-1] != terminal_binding:
        raise RelevanceEntrySourceError("Evidence network terminal is not the current control head")

    session_event = state.events[0]
    if (
        session_event.event_kind is not ControlEventKind.SESSION_STARTED
        or session_event.session_artifact is None
    ):
        raise RelevanceEntrySourceError("Control session Artifact is missing")
    session_payload = control.verify_child_artifact(
        task_id=task_id,
        artifact=session_event.session_artifact,
    )
    if session_payload != state.session.to_dict():
        raise RelevanceEntrySourceError("Control session Artifact drifted")

    entry_binding = bindings[ControlAction.AUTHOR_EVIDENCE_ENTRY]
    entry = EvidenceEntryBundleStore(root).load(
        task_id=task_id,
        evidence_entry_bundle_id=str(entry_binding.child_result_id),
    )
    if (
        entry_binding.child_result_type != "evidence_entry_bundle"
        or entry_binding.child_artifact != entry.artifact_index_artifact
        or entry.manifest.get("status") != "APPROVED_FOR_RESEARCHER_DECISION"
        or entry.artifact_index.get("terminal_status") != "RESEARCHER_DECISION_REQUIRED"
    ):
        raise RelevanceEntrySourceError("Evidence entry binding is not approved")

    decision_binding = bindings[ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS]
    decision_intent = intents[str(decision_binding.source_action_intent_event_id)]
    decision = EvidenceNetworkDecisionStore(root).load(
        task_id=task_id,
        evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
    )
    if (
        decision_intent.evidence_entry_bundle_id != entry.evidence_entry_bundle_id
        or decision_binding.child_result_type != "evidence_network_researcher_decision"
        or decision_binding.child_result_id != decision.decision.decision_id
        or decision_binding.child_artifact != decision.decision_artifact
        or decision.decision.action is not EvidenceNetworkDecisionAction.APPROVE
        or not all(decision.decision.confirmations.values())
        or decision.decision.evidence_entry_index_artifact != entry.artifact_index_artifact
    ):
        raise RelevanceEntrySourceError("Evidence network decision differs from the approved entry")

    execute_intent = intents[str(terminal_binding.source_action_intent_event_id)]
    if (
        execute_intent.evidence_network_attempt_id is None
        or execute_intent.evidence_entry_bundle_id != entry.evidence_entry_bundle_id
        or execute_intent.evidence_network_decision_id != decision.decision.decision_id
        or execute_intent.evidence_attempt_generation != 1
    ):
        raise RelevanceEntrySourceError(
            "Evidence network execution intent differs from its predecessors"
        )
    attempt = EvidenceNetworkAttemptStore(root).load(
        task_id=task_id,
        attempt_id=execute_intent.evidence_network_attempt_id,
    )
    terminal = attempt.terminal
    terminal_artifact = attempt.terminal_artifact
    if (
        terminal is None
        or terminal_artifact is None
        or terminal_binding.child_result_type != "evidence_network_terminal"
        or terminal_binding.child_result_id != terminal.terminal_id
        or terminal_binding.child_artifact != terminal_artifact
        or terminal.schema_version != "0.2.0"
        or terminal.terminal_class is not EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
        or terminal.search_status != "COMPLETE"
        or terminal.citation_status != "VERIFIED"
        or terminal.query_semantic_status != "PASS"
        or terminal.normalized_failure_code is not None
        or not terminal.credential_scan_passed
        or terminal.recovery_decision_artifacts
        or any(
            event.event_type is EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED
            for event in attempt.events
        )
    ):
        raise RelevanceEntrySourceError(
            "Evidence network attempt is not a clean prospective terminal"
        )

    release = EvidenceNetworkReleaseStore(root).load(
        task_id=task_id,
        release_id=attempt.context.execution_release_id,
    )
    if (
        release.release.schema_version not in {"0.2.0", "0.3.0"}
        or release.release.release_status != "READY_FOR_NETWORK_EXECUTION"
        or release.release.blocker_codes
        or release.release_artifact != attempt.context.execution_release_artifact
        or release.release_artifact != terminal.execution_release_artifact
        or release.release.release_sha256 != attempt.context.execution_release_sha256
        or release.release.release_sha256 != terminal.execution_release_sha256
        or release.release.release_sha256 != execute_intent.evidence_execution_release_sha256
        or release.release.source_control_revision != decision_binding.control_revision
        or release.release.source_control_event_sha256 != control_event_sha256(decision_binding)
        or release.release.evidence_entry_index_artifact != entry.artifact_index_artifact
        or release.release.decision_artifact != decision.decision_artifact
    ):
        raise RelevanceEntrySourceError("Evidence network release differs from current authority")

    if (
        attempt.context.schema_version != "0.2.0"
        or attempt.context.task_id != task_id
        or attempt.context.control_session_id != state.session.control_session_id
        or attempt.context.source_action_intent_event_id != execute_intent.event_id
        or attempt.context.source_action_key_sha256 != execute_intent.action_key_sha256
        or attempt.context.evidence_entry_bundle_id != entry.evidence_entry_bundle_id
        or attempt.context.evidence_entry_index_artifact != entry.artifact_index_artifact
        or attempt.context.decision_id != decision.decision.decision_id
        or attempt.context.decision_artifact != decision.decision_artifact
        or attempt.context_artifact != terminal.attempt_context_artifact
        or terminal.decision_id != decision.decision.decision_id
        or terminal.decision_artifact != decision.decision_artifact
    ):
        raise RelevanceEntrySourceError(
            "Evidence network attempt context differs from current authority"
        )

    artifacts = EvidenceArtifactStore(root)
    search, search_artifact = _load_terminal_search(
        artifacts=artifacts,
        task_id=task_id,
        reference=terminal.search_manifest_artifact,
    )
    citation, citation_artifact = _load_terminal_citation(
        artifacts=artifacts,
        task_id=task_id,
        reference=terminal.citation_manifest_artifact,
    )
    semantic = require_prospective_query_semantic_pass(
        runs_root=root,
        search=search,
    )
    if (
        semantic.report.status is not QuerySemanticValidationStatus.PASS
        or semantic.report.validation_mode is not QuerySemanticValidationMode.PROSPECTIVE_GATE
        or not semantic.report.can_support_managed_relevance_entry
        or semantic.report_artifact != terminal.query_semantic_validation_artifact
    ):
        raise RelevanceEntrySourceError("Query Semantic proof does not authorize managed Relevance")

    if (
        search.schema_version != "3.0.0"
        or search.status is not EvidenceManifestStatus.COMPLETE
        or not 1 <= search.returned_count <= 20
        or search.returned_count != len(search.records)
        or len({record.pmid for record in search.records}) != len(search.records)
        or citation.schema_version != "4.0.0"
        or citation.status is not CitationVerificationStatus.VERIFIED
        or not citation.can_proceed_to_relevance_screening
        or citation.incomplete_count != 0
        or citation.conflict_count != 0
        or citation.requested_count != search.returned_count
        or citation.verified_count != search.returned_count
        or tuple(record.pmid for record in citation.records)
        != tuple(record.pmid for record in search.records)
        or citation.publication_integrity_status != "CLEAR"
        or citation.publication_integrity_blocked_count != 0
        or citation.publication_integrity_clear_count != citation.requested_count
    ):
        raise RelevanceEntrySourceError("Search or Citation manifest is not eligible for Relevance")

    provenance = search.execution_provenance
    citation_provenance = citation.execution_provenance
    if provenance is None or citation_provenance is None:
        raise RelevanceEntrySourceError("Managed Evidence provenance is missing")
    _verify_managed_provenance(
        provenance=provenance.to_dict(),
        expected_operation="SEARCH",
        expected_generation=terminal.network_generations.get("SEARCH"),
        state=state,
        execute_intent=execute_intent,
        entry=entry,
        decision=decision,
        release=release,
        attempt=attempt,
    )
    _verify_managed_provenance(
        provenance=citation_provenance.to_dict(),
        expected_operation="CITATION",
        expected_generation=terminal.network_generations.get("CITATION"),
        state=state,
        execute_intent=execute_intent,
        entry=entry,
        decision=decision,
        release=release,
        attempt=attempt,
    )
    if (
        citation_provenance.upstream_manifest_artifact is None
        or asdict(citation_provenance.upstream_manifest_artifact) != search_artifact
    ):
        raise RelevanceEntrySourceError("Citation manifest does not bind the exact Search manifest")

    node = dict(entry.candidate.selected_question_node)
    question = str(node.get("question", "")).strip()
    graph_artifact = asdict(provenance.research_question_graph_artifact)
    if (
        not question
        or entry.candidate.research_question_graph_id != provenance.research_question_graph_id
        or str(node.get("node_id")) != provenance.research_question_node_id
        or _provenance_node_sha256(node) != provenance.research_question_node_sha256
        or entry.candidate.source_decomposition_bundle_artifact
        != asdict(provenance.source_decomposition_bundle_artifact)
        or decision.decision.selected_question_node_id != provenance.research_question_node_id
        or release.release.selected_question_node_id != provenance.research_question_node_id
    ):
        raise RelevanceEntrySourceError(
            "Frozen research question node differs from Evidence provenance"
        )

    return VerifiedRelevanceEntrySource(
        control_state=state,
        control_session_artifact=dict(session_event.session_artifact),
        control_head_event_sha256=control_event_sha256(state.events[-1]),
        evidence_entry=entry,
        network_decision=decision,
        network_release=release,
        network_attempt=attempt,
        search_manifest=search,
        search_manifest_artifact=search_artifact,
        query_semantic_validation=semantic,
        citation_manifest=citation,
        citation_manifest_artifact=citation_artifact,
        research_question_graph_artifact=graph_artifact,
        research_question_node=node,
        research_question=question,
    )


def _bound_control_actions(
    state: ControlState,
) -> tuple[
    dict[str, ControlEvent],
    dict[ControlAction, ControlEvent],
    list[ControlAction],
]:
    intents = {
        event.event_id: event
        for event in state.events
        if event.event_kind is ControlEventKind.ACTION_INTENT
    }
    bindings: dict[ControlAction, ControlEvent] = {}
    bound_actions: list[ControlAction] = []
    for event in state.events:
        if event.event_kind is not ControlEventKind.ACTION_BINDING:
            continue
        intent = intents.get(str(event.source_action_intent_event_id))
        if intent is None or intent.action_type is None:
            raise RelevanceEntrySourceError("Control binding lacks one exact source intent")
        if intent.action_type in bindings:
            raise RelevanceEntrySourceError(
                "Managed Relevance source contains duplicate bound actions"
            )
        bindings[intent.action_type] = event
        bound_actions.append(intent.action_type)
    if any(action not in bindings for action in _REQUIRED_BOUND_SUFFIX):
        raise RelevanceEntrySourceError(
            "Managed Relevance source is missing a required bound action"
        )
    return intents, bindings, bound_actions


def _load_terminal_search(
    *,
    artifacts: EvidenceArtifactStore,
    task_id: str,
    reference: dict[str, Any] | None,
) -> tuple[EvidenceSearchManifest, dict[str, Any]]:
    if reference is None:
        raise RelevanceEntrySourceError("Network terminal lacks Search Artifact")
    parts = Path(str(reference.get("relative_path", ""))).parts
    if len(parts) != 4 or parts[:2] != (task_id, "evidence"):
        raise RelevanceEntrySourceError("Search Artifact path is not task-local")
    manifest = artifacts.load_evidence_manifest(
        task_id=task_id,
        manifest_id=parts[2],
    )
    exact = asdict(artifacts.evidence_manifest_reference(manifest))
    if exact != reference:
        raise RelevanceEntrySourceError("Search terminal Artifact drifted")
    return manifest, exact


def _load_terminal_citation(
    *,
    artifacts: EvidenceArtifactStore,
    task_id: str,
    reference: dict[str, Any] | None,
) -> tuple[CitationVerificationManifest, dict[str, Any]]:
    if reference is None:
        raise RelevanceEntrySourceError("Network terminal lacks Citation Artifact")
    parts = Path(str(reference.get("relative_path", ""))).parts
    if len(parts) != 6 or parts[:2] != (task_id, "evidence") or parts[3] != "citation_verification":
        raise RelevanceEntrySourceError("Citation Artifact path is not task-local")
    manifest = artifacts.load_citation_manifest(
        task_id=task_id,
        evidence_manifest_id=parts[2],
        verification_id=parts[4],
    )
    exact = asdict(artifacts.citation_manifest_reference(manifest))
    if exact != reference:
        raise RelevanceEntrySourceError("Citation terminal Artifact drifted")
    return manifest, exact


def _verify_managed_provenance(
    *,
    provenance: dict[str, Any],
    expected_operation: str,
    expected_generation: int | None,
    state: ControlState,
    execute_intent: ControlEvent,
    entry: EvidenceEntryBundle,
    decision: EvidenceNetworkDecisionBundle,
    release: EvidenceNetworkReleaseBundle,
    attempt: EvidenceNetworkAttemptBundle,
) -> None:
    if (
        expected_generation is None
        or provenance.get("schema_version") != "2.0.0"
        or provenance.get("control_session_id") != state.session.control_session_id
        or provenance.get("source_control_action_intent_event_id") != execute_intent.event_id
        or provenance.get("source_control_action_key_sha256") != execute_intent.action_key_sha256
        or provenance.get("evidence_entry_bundle_id") != entry.evidence_entry_bundle_id
        or provenance.get("evidence_network_decision_id") != decision.decision.decision_id
        or provenance.get("evidence_execution_release_sha256") != release.release.release_sha256
        or provenance.get("evidence_network_attempt_id") != attempt.context.attempt_id
        or provenance.get("operation_kind") != expected_operation
        or provenance.get("generation") != expected_generation
        or provenance.get("attempt_context_artifact") != attempt.context_artifact
    ):
        raise RelevanceEntrySourceError(
            f"{expected_operation} provenance differs from current authority"
        )


def _provenance_node_sha256(node: dict[str, Any]) -> str:
    """Match the pre-existing Evidence provenance canonicalization contract."""

    content = json.dumps(
        node,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()
