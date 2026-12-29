from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskControlStoreError,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.model_handoff import (
    build_model_action_receipt,
)
from pca_research_agent.evidence.relevance import RelevanceWorkflowStore
from pca_research_agent.evidence.relevance_access import (
    RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION,
    RELEVANCE_MODEL_ACCESS_CONFIRMATIONS,
    RelevanceAccessError,
    RelevanceAccessStore,
)
from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryStore,
    RelevanceScreeningEntryStoreError,
)
from pca_research_agent.evidence.relevance_failure_terminal import (
    RELEVANCE_FAILURE_CONFIRMATIONS,
    RelevanceAttemptFailureTerminalError,
    RelevanceAttemptFailureTerminalStore,
)
from pca_research_agent.evidence.relevance_proposal_bundle import (
    RelevanceProposalBundleError,
    RelevanceProposalBundleStore,
)
from pca_research_agent.evidence.relevance_result_bundle import (
    RelevanceResultBundleError,
    RelevanceResultBundleStore,
)
from pca_research_agent.evidence.relevance_result_decision import (
    RELEVANCE_RESULT_CONFIRMATIONS,
    RelevanceResultDecisionError,
    RelevanceResultResearcherDecisionStore,
)
from tests.unit.test_relevance_entry_source import _coordinator
from tests.unit.test_research_task_control_store import _child_artifact


class _PersistThenFailOnce:
    def __init__(self, delegate: RelevanceScreeningEntryStore) -> None:
        self._delegate = delegate
        self.failed = False

    def persist(self, entry):
        bundle = self._delegate.persist(entry)
        if not self.failed:
            self.failed = True
            raise RelevanceScreeningEntryStoreError("simulated process interruption")
        return bundle

    def load(self, *, task_id: str, relevance_entry_id: str):
        return self._delegate.load(
            task_id=task_id,
            relevance_entry_id=relevance_entry_id,
        )


class _PersistReleaseThenFailOnce:
    def __init__(self, delegate: RelevanceAccessStore) -> None:
        self._delegate = delegate
        self.failed = False

    def persist_decision(self, **kwargs):
        return self._delegate.persist_decision(**kwargs)

    def load_decision(self, **kwargs):
        return self._delegate.load_decision(**kwargs)

    def persist_release(self, **kwargs):
        bundle = self._delegate.persist_release(**kwargs)
        if not self.failed:
            self.failed = True
            raise RelevanceAccessError("simulated release interruption")
        return bundle

    def load_release(self, **kwargs):
        return self._delegate.load_release(**kwargs)


class _PersistCancellationThenFailOnce:
    def __init__(self, delegate: RelevanceAccessStore) -> None:
        self._delegate = delegate
        self.failed = False

    def load_decision(self, **kwargs):
        return self._delegate.load_decision(**kwargs)

    def load_release(self, **kwargs):
        return self._delegate.load_release(**kwargs)

    def persist_cancellation(self, **kwargs):
        bundle = self._delegate.persist_cancellation(**kwargs)
        if not self.failed:
            self.failed = True
            raise RelevanceAccessError("simulated cancellation interruption")
        return bundle

    def load_cancellation(self, **kwargs):
        return self._delegate.load_cancellation(**kwargs)


class _PersistProposalThenFailOnce:
    def __init__(self, delegate: RelevanceProposalBundleStore) -> None:
        self._delegate = delegate
        self.failed = False

    def persist(self, bundle):
        stored = self._delegate.persist(bundle)
        if not self.failed:
            self.failed = True
            raise RelevanceProposalBundleError("simulated Proposal interruption")
        return stored

    def load(self, **kwargs):
        return self._delegate.load(**kwargs)


class _PersistResultThenFailOnce:
    def __init__(self, delegate: RelevanceResultBundleStore) -> None:
        self._delegate = delegate
        self.failed = False

    def persist(self, bundle):
        stored = self._delegate.persist(bundle)
        if not self.failed:
            self.failed = True
            raise RelevanceResultBundleError("simulated result interruption")
        return stored

    def load(self, **kwargs):
        return self._delegate.load(**kwargs)


class _PersistResultDecisionThenFailOnce:
    def __init__(self, delegate: RelevanceResultResearcherDecisionStore) -> None:
        self._delegate = delegate
        self.failed = False

    def persist(self, **kwargs):
        bundle = self._delegate.persist(**kwargs)
        if not self.failed:
            self.failed = True
            raise RelevanceResultDecisionError(
                "simulated result decision interruption"
            )
        return bundle

    def load(self, **kwargs):
        return self._delegate.load(**kwargs)


class _PersistFailureThenFailOnce:
    def __init__(self, delegate: RelevanceAttemptFailureTerminalStore) -> None:
        self._delegate = delegate
        self.failed = False

    def persist(self, **kwargs):
        bundle = self._delegate.persist(**kwargs)
        if not self.failed:
            self.failed = True
            raise RelevanceAttemptFailureTerminalError(
                "simulated failure-terminal interruption"
            )
        return bundle

    def load(self, **kwargs):
        return self._delegate.load(**kwargs)

    def load_if_present(self, **kwargs):
        return self._delegate.load_if_present(**kwargs)


def _model_plan() -> dict[str, list[dict[str, str]]]:
    return {
        "RelevanceProposal": [
            {
                "model_provider_label": "OpenAI",
                "model_name_label": "GPT-5.6",
                "host_client_label": "Codex",
            }
        ],
        "RelevanceScientificReview": [
            {
                "model_provider_label": "Anthropic",
                "model_name_label": "Claude Opus 5",
                "host_client_label": "Claude Code",
            }
        ],
    }


def _access_decision(action: str) -> dict[str, object]:
    positive = action == "APPROVE"
    return {
        "action": action,
        "researcher_id": "researcher-local-1",
        "decision_reason": f"{action} only this exact abstract batch.",
        "confirmations": {
            key: positive for key in RELEVANCE_MODEL_ACCESS_CONFIRMATIONS
        },
        "model_plan": (
            _model_plan()
            if positive
            else {
                "RelevanceProposal": [],
                "RelevanceScientificReview": [],
            }
        ),
    }


def _cancellation(confirmed: bool = True) -> dict[str, object]:
    return {
        "researcher_id": "researcher-local-1",
        "cancellation_reason": "Stop before any abstract is sent to a model.",
        "confirmation": {
            RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION: confirmed,
        },
    }


def _proposal_executor() -> dict[str, str]:
    return {
        "model_provider_label": "OpenAI",
        "model_name_label": "GPT-5.6",
        "host_client_label": "Codex",
    }


def _proposal_output(prepared: dict[str, object]) -> dict[str, object]:
    context = prepared["context_packet"]
    assert isinstance(context, dict)
    external_data = context["external_data"]
    assert isinstance(external_data, dict)
    records = external_data["records"]
    assert isinstance(records, list) and len(records) == 1
    source = records[0]
    assert isinstance(source, dict)
    abstract = str(source["abstract_text"])
    span = abstract[: min(80, len(abstract))]
    decision = "RELEVANT" if span else "INSUFFICIENT_ABSTRACT"
    task_context = context["task_context"]
    assert isinstance(task_context, dict)
    return {
        "schema_version": "1.0.0",
        "workflow_id": task_context["workflow_id"],
        "model_provenance": {
            "provider": "OpenAI",
            "model": "GPT-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "xhigh",
        },
        "records": [
            {
                "pmid": source["pmid"],
                "decision": decision,
                "rationale": (
                    "The abstract directly addresses the frozen question."
                    if span
                    else "No abstract is available for a relevance decision."
                ),
                "evidence_spans": [span] if span else [],
                "limitations": ["Abstract-only assessment."],
                "confidence": 0.82,
            }
        ],
    }


def _proposal_host_assertion(
    *,
    provider: str = "OpenAI",
    model: str = "GPT-5.6",
    client: str = "Codex",
) -> dict[str, object]:
    return {
        "stage_name": "RelevanceProposal",
        "host_tool_name": "codex_host",
        "host_bridge_contract_version": "0.3.0",
        "model_provider_label": provider,
        "model_name_label": model,
        "host_client_label": client,
        "host_session_label_sha256": "9" * 64,
        "usage_disposition": "UNAVAILABLE",
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }


def _review_executor() -> dict[str, str]:
    return {
        "model_provider_label": "Anthropic",
        "model_name_label": "Claude Opus 5",
        "host_client_label": "Claude Code",
    }


def _blind_assessment(prepared: dict[str, object]) -> dict[str, object]:
    context = prepared["context_packet"]
    assert isinstance(context, dict)
    task_context = context["task_context"]
    external_data = context["external_data"]
    assert isinstance(task_context, dict)
    assert isinstance(external_data, dict)
    records = external_data["records"]
    assert isinstance(records, list) and len(records) == 1
    source = records[0]
    assert isinstance(source, dict)
    abstract = str(source["abstract_text"])
    span = abstract[: min(80, len(abstract))]
    return {
        "schema_version": "1.0.0",
        "workflow_id": task_context["workflow_id"],
        "independent_review": True,
        "model_provenance": {
            "provider": "Anthropic",
            "model": "Claude Opus 5",
            "mode": "CLAUDE_CODE_HOST",
            "reasoning_effort": "high",
        },
        "records": [
            {
                "pmid": source["pmid"],
                "status": "DECIDED",
                "decision": "RELEVANT" if span else "INSUFFICIENT_ABSTRACT",
                "rationale": (
                    "The abstract independently addresses the frozen question."
                    if span
                    else "No abstract is available for a relevance decision."
                ),
                "evidence_spans": [span] if span else [],
                "confidence": 0.8,
            }
        ],
    }


def _review_host_assertion(
    *,
    session_sha256: str = "a" * 64,
) -> dict[str, object]:
    return {
        "stage_name": "RelevanceScientificReview",
        "host_tool_name": "claude_code_host",
        "host_bridge_contract_version": "0.3.0",
        "model_provider_label": "Anthropic",
        "model_name_label": "Claude Opus 5",
        "host_client_label": "Claude Code",
        "host_session_label_sha256": session_sha256,
        "usage_disposition": "UNAVAILABLE",
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }


def _result_decision(action: str) -> dict[str, object]:
    return {
        "action": action,
        "researcher_id": "researcher-local-1",
        "decision_reason": f"{action} only this exact Relevance result.",
        "confirmations": {
            key: True for key in RELEVANCE_RESULT_CONFIRMATIONS
        },
    }


def _failure_report(
    failure_class: str = "OUTPUT_ATTRIBUTION_LOST",
) -> dict[str, object]:
    return {
        "failure_class": failure_class,
        "failure_reason": (
            "The Host action may have completed, but no output can be "
            "safely attributed to the prepared request."
        ),
        "confirmation": {
            key: True for key in RELEVANCE_FAILURE_CONFIRMATIONS
        },
    }


def _record_failure(
    coordinator,
    *,
    task_id: str,
    report: dict[str, object] | None = None,
    expected_control_revision: int | None = None,
    expected_action_key_sha256: str | None = None,
):
    state = coordinator._control.state(task_id)
    host_intents = [
        event
        for event in state.events
        if event.action_type
        in {
            ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
            ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
        }
        and event.action_key_sha256 is not None
    ]
    assert host_intents
    return coordinator.record_research_task_relevance_attempt_failure(
        task_id=task_id,
        expected_control_revision=(
            state.control_revision
            if expected_control_revision is None
            else expected_control_revision
        ),
        expected_action_key_sha256=(
            str(host_intents[-1].action_key_sha256)
            if expected_action_key_sha256 is None
            else expected_action_key_sha256
        ),
        failure_report=_failure_report() if report is None else report,
    )


def _prepared_blind_review(tmp_path: Path, task_id: str):
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    proposal_prepared = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    coordinator.record_research_task_relevance_proposal_result(
        task_id=task_id,
        proposal_output=_proposal_output(proposal_prepared),
        host_assertion=_proposal_host_assertion(),
    )
    prepared = coordinator.prepare_research_task_relevance_scientific_review_action(
        task_id=task_id,
        executor_assertion=_review_executor(),
    )
    return coordinator, factory, prepared


def _drift_relevance_mapper_identity(coordinator) -> None:
    current = coordinator._relevance_runtime_registry
    coordinator._relevance_runtime_registry = SimpleNamespace(
        registry_sha256="e" * 64,
        registration=replace(
            current.registration,
            review_mapper_truth_table_sha256="f" * 64,
        ),
    )


def test_task_facing_prepare_freezes_entry_without_model_or_network_access(
    tmp_path: Path,
) -> None:
    task_id = "m4i-task-facing-entry"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    network_calls = list(factory.client.calls)

    prepared = coordinator.prepare_research_task_relevance_entry(task_id=task_id)

    assert prepared["control_revision"] == 11
    assert prepared["status"] == "RELEVANCE_MODEL_ACCESS_DECISION_REQUIRED"
    assert prepared["next_action"] == ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS
    assert prepared["action_owner"] == "RESEARCHER"
    assert prepared["automatic_action_allowed"] is False
    assert prepared["permissions"]["control_decide_relevance_model_access"] is True
    assert prepared["delegated_state"]["record_count"] == 1
    assert prepared["delegated_state"]["model_access_authorized"] is False
    assert prepared["delegated_state"]["screening_executed"] is False
    assert prepared["delegated_state"]["can_enter_claim_ledger"] is False
    assert factory.construction_count == 1
    assert factory.client.calls == network_calls

    state = coordinator._control.state(task_id)
    assert state.events[-2].schema_version == "7.0.0"
    assert state.events[-2].action_type is ControlAction.PREPARE_RELEVANCE_ENTRY
    assert state.events[-1].child_result_type == "relevance_screening_entry"
    entry_id = str(state.events[-1].child_result_id)
    bundle = RelevanceScreeningEntryStore(tmp_path).load(
        task_id=task_id,
        relevance_entry_id=entry_id,
    )
    assert bundle.entry.source_control_revision == 9
    assert bundle.entry.control_head_event_id == state.events[8].event_id
    assert bundle.entry.record_count == 1
    assert bundle.entry.model_access_authorized is False
    snapshot = RelevanceWorkflowStore(tmp_path).load_stage(
        task_id=task_id,
        workflow_id=bundle.entry.relevance_workflow_id,
        artifact_type="abstract_snapshot",
    )
    assert snapshot["schema_version"] == "2.0.0"
    assert len(snapshot["records"]) == 1

    replay = coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    inspected = coordinator.inspect(task_id=task_id)
    assert replay == inspected == prepared
    assert coordinator._control.state(task_id).control_revision == 11
    assert factory.client.calls == network_calls


def test_task_facing_prepare_recovers_exact_child_after_interruption(
    tmp_path: Path,
) -> None:
    task_id = "m4i-task-facing-recovery"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    network_calls = list(factory.client.calls)
    durable_store = RelevanceScreeningEntryStore(tmp_path)
    coordinator._relevance_entries = _PersistThenFailOnce(durable_store)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="simulated process interruption",
    ):
        coordinator.prepare_research_task_relevance_entry(task_id=task_id)

    interrupted = coordinator._control.state(task_id)
    assert interrupted.control_revision == 10
    assert interrupted.pending_action_intent is not None
    assert (
        interrupted.pending_action_intent.action_type
        is ControlAction.PREPARE_RELEVANCE_ENTRY
    )
    assert coordinator.inspect(task_id=task_id)["status"] == (
        "RELEVANCE_ENTRY_RECOVERY_REQUIRED"
    )
    coordinator._relevance_entries = durable_store

    recovered = coordinator.prepare_research_task_relevance_entry(task_id=task_id)

    assert recovered["control_revision"] == 11
    assert recovered["status"] == "RELEVANCE_MODEL_ACCESS_DECISION_REQUIRED"
    final_state = coordinator._control.state(task_id)
    assert final_state.pending_action_intent is None
    assert final_state.events[-1].source_action_intent_event_id == (
        interrupted.pending_action_intent.event_id
    )
    assert factory.client.calls == network_calls


def test_access_approval_creates_unconsumed_single_use_release_only(
    tmp_path: Path,
) -> None:
    task_id = "m4i-access-approve"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    network_calls = list(factory.client.calls)

    approved = coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )

    assert approved["control_revision"] == 13
    assert approved["status"] == "READY_FOR_RELEVANCE_PROPOSAL"
    assert approved["next_action"] == ControlAction.EXECUTE_RELEVANCE_PROPOSAL
    assert approved["automatic_action_allowed"] is False
    assert approved["permissions"]["control_execute_relevance_proposal"] is True
    assert approved["permissions"]["control_cancel_relevance_model_access"] is True
    delegated = approved["delegated_state"]
    assert delegated["model_access_authorized"] is True
    assert delegated["release_consumed"] is False
    assert delegated["screening_executed"] is False
    release = delegated["execution_release"]
    assert release["single_use"] is True
    assert release["no_network"] is True
    assert release["runtime_verifiable_model_identity"] is False
    assert release["stage_sequence"] == [
        "RelevanceProposal",
        "LocalDeterministicCheck",
        "RelevanceScientificReview",
    ]
    assert factory.client.calls == network_calls

    state = coordinator._control.state(task_id)
    entry_binding = state.events[10]
    entry_bundle = RelevanceScreeningEntryStore(tmp_path).load(
        task_id=task_id,
        relevance_entry_id=str(entry_binding.child_result_id),
    )
    access_store = RelevanceAccessStore(tmp_path)
    decision_bundle = access_store.load_decision(entry_bundle=entry_bundle)
    loaded_release = access_store.load_release(
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
        release_id=release["relevance_execution_release_id"],
    )
    assert loaded_release.release.to_dict() == release
    assert (
        decision_bundle.decision.model_plan["RelevanceProposal"][0]
        .executor_identity_sha256
        != decision_bundle.decision.model_plan["RelevanceScientificReview"][0]
        .executor_identity_sha256
    )

    replay = coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    assert replay == approved
    assert coordinator._control.state(task_id).control_revision == 13
    assert factory.client.calls == network_calls


def test_access_rejection_is_terminal_and_creates_no_release_or_model_call(
    tmp_path: Path,
) -> None:
    task_id = "m4i-access-reject"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    network_calls = list(factory.client.calls)

    rejected = coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("REJECT"),
    )

    assert rejected["control_revision"] == 13
    assert rejected["status"] == "RELEVANCE_MODEL_ACCESS_REJECTED"
    assert rejected["next_action"] == "NONE"
    assert all(not value for value in rejected["permissions"].values())
    assert rejected["delegated_state"]["model_access_authorized"] is False
    assert not (tmp_path / task_id / "relevance" / "execution_releases").exists()
    assert factory.client.calls == network_calls


def test_access_approval_recovers_persisted_decision_and_release_without_model_call(
    tmp_path: Path,
) -> None:
    task_id = "m4i-access-recovery"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    network_calls = list(factory.client.calls)
    durable_store = RelevanceAccessStore(tmp_path)
    coordinator._relevance_access = _PersistReleaseThenFailOnce(durable_store)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="simulated release interruption",
    ):
        coordinator.decide_research_task_relevance_model_access(
            task_id=task_id,
            researcher_decision=_access_decision("APPROVE"),
        )

    interrupted = coordinator._control.state(task_id)
    assert interrupted.control_revision == 12
    assert interrupted.pending_action_intent is not None
    assert (
        interrupted.pending_action_intent.action_type
        is ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS
    )
    assert coordinator.inspect(task_id=task_id)["status"] == (
        "RELEVANCE_MODEL_ACCESS_DECISION_RECOVERY_REQUIRED"
    )
    coordinator._relevance_access = durable_store

    recovered = coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )

    assert recovered["control_revision"] == 13
    assert recovered["status"] == "READY_FOR_RELEVANCE_PROPOSAL"
    assert coordinator._control.state(task_id).pending_action_intent is None
    assert factory.client.calls == network_calls


def test_invalid_access_approval_is_rejected_before_control_intent(
    tmp_path: Path,
) -> None:
    task_id = "m4i-access-invalid"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    network_calls = list(factory.client.calls)
    decision = _access_decision("APPROVE")
    decision["model_plan"] = {
        "RelevanceProposal": [],
        "RelevanceScientificReview": _model_plan()["RelevanceScientificReview"],
    }

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="require 1-8 allowed executors",
    ):
        coordinator.decide_research_task_relevance_model_access(
            task_id=task_id,
            researcher_decision=decision,
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 11
    assert state.pending_action_intent is None
    assert factory.client.calls == network_calls


def test_unconsumed_access_release_can_be_cancelled_irreversibly(
    tmp_path: Path,
) -> None:
    task_id = "m4i-access-cancel"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    network_calls = list(factory.client.calls)

    cancelled = coordinator.cancel_research_task_relevance_model_access(
        task_id=task_id,
        cancellation=_cancellation(),
    )

    assert cancelled["control_revision"] == 15
    assert cancelled["status"] == "RELEVANCE_MODEL_ACCESS_CANCELLED"
    assert cancelled["next_action"] == "NONE"
    assert all(not value for value in cancelled["permissions"].values())
    assert cancelled["delegated_state"]["release_cancelled"] is True
    assert cancelled["delegated_state"]["release_consumed"] is False
    assert cancelled["delegated_state"]["model_access_authorized"] is False
    assert cancelled["delegated_state"]["screening_executed"] is False
    assert factory.client.calls == network_calls

    replay = coordinator.cancel_research_task_relevance_model_access(
        task_id=task_id,
        cancellation=_cancellation(),
    )
    assert replay == cancelled == coordinator.inspect(task_id=task_id)
    assert coordinator._control.state(task_id).control_revision == 15
    assert factory.client.calls == network_calls


def test_access_cancellation_requires_final_confirmation_before_intent(
    tmp_path: Path,
) -> None:
    task_id = "m4i-access-cancel-invalid"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    network_calls = list(factory.client.calls)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="exact final confirmation",
    ):
        coordinator.cancel_research_task_relevance_model_access(
            task_id=task_id,
            cancellation=_cancellation(False),
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 13
    assert state.pending_action_intent is None
    assert coordinator.inspect(task_id=task_id)["status"] == (
        "READY_FOR_RELEVANCE_PROPOSAL"
    )
    assert factory.client.calls == network_calls


def test_access_cancellation_recovers_exact_persisted_record(
    tmp_path: Path,
) -> None:
    task_id = "m4i-access-cancel-recovery"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    network_calls = list(factory.client.calls)
    durable_store = RelevanceAccessStore(tmp_path)
    coordinator._relevance_access = _PersistCancellationThenFailOnce(
        durable_store
    )

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="simulated cancellation interruption",
    ):
        coordinator.cancel_research_task_relevance_model_access(
            task_id=task_id,
            cancellation=_cancellation(),
        )

    interrupted = coordinator._control.state(task_id)
    assert interrupted.control_revision == 14
    assert interrupted.pending_action_intent is not None
    assert (
        interrupted.pending_action_intent.action_type
        is ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS
    )
    assert coordinator.inspect(task_id=task_id)["status"] == (
        "RELEVANCE_MODEL_ACCESS_CANCELLATION_RECOVERY_REQUIRED"
    )
    coordinator._relevance_access = durable_store

    recovered = coordinator.cancel_research_task_relevance_model_access(
        task_id=task_id,
        cancellation=_cancellation(),
    )

    assert recovered["control_revision"] == 15
    assert recovered["status"] == "RELEVANCE_MODEL_ACCESS_CANCELLED"
    assert coordinator._control.state(task_id).pending_action_intent is None
    assert factory.client.calls == network_calls


def test_proposal_prepare_consumes_release_without_running_model_or_network(
    tmp_path: Path,
) -> None:
    task_id = "m4i-proposal-prepare"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    network_calls = list(factory.client.calls)

    prepared = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )

    assert prepared["schema_version"] == "0.3.0"
    assert prepared["status"] == "RELEVANCE_PROPOSAL_MODEL_RESULT_REQUIRED"
    assert prepared["control_revision"] == 14
    assert prepared["action_type"] == "EXECUTE_RELEVANCE_PROPOSAL"
    assert prepared["expected_stage_names"] == ["RelevanceProposal"]
    assert prepared["release_consumed"] is True
    assert prepared["no_network"] is True
    assert len(prepared["context_packet"]["external_data"]["records"]) == 1
    request = prepared["model_action_request"]
    assert request["schema_version"] == "0.3.0"
    assert request["no_network"] is True
    assert request["external_data_artifact"]["artifact_type"] == (
        "abstract_snapshot"
    )
    serialized_request = json.dumps(request, sort_keys=True)
    assert "abstract_text" not in serialized_request
    assert "external_data" not in request

    state = coordinator._control.state(task_id)
    assert state.control_revision == 14
    assert state.pending_action_intent is not None
    assert state.pending_action_intent.schema_version == "7.0.0"
    assert (
        state.pending_action_intent.action_type
        is ControlAction.EXECUTE_RELEVANCE_PROPOSAL
    )
    assert state.pending_action_intent.model_action_request_artifact == (
        prepared["model_action_request_artifact"]
    )
    assert not list(
        (tmp_path / task_id / "relevance").rglob("relevance_proposal.json")
    )
    assert factory.client.calls == network_calls

    inspected = coordinator.inspect(task_id=task_id)
    assert inspected["status"] == "RELEVANCE_PROPOSAL_MODEL_RESULT_REQUIRED"
    assert inspected["action_owner"] == "MODEL"
    assert inspected["permissions"]["control_adopt_relevance_proposal"] is True
    assert inspected["permissions"]["control_cancel_relevance_model_access"] is False
    assert inspected["next_action_context"]["model_action_request_id"] == (
        request["model_action_request_id"]
    )
    assert inspected["next_action_context"]["release_consumed"] is True

    replay = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    assert replay == prepared
    assert coordinator._control.state(task_id).control_revision == 14
    assert factory.client.calls == network_calls


def test_proposal_prepare_rejects_off_allowlist_executor_before_intent(
    tmp_path: Path,
) -> None:
    task_id = "m4i-proposal-off-allowlist"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    network_calls = list(factory.client.calls)
    request_root = tmp_path / task_id / "model_actions" / "requests"
    request_files_before = set(request_root.glob("*.json"))

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="RELEVANCE_STAGE_EXECUTOR_NOT_APPROVED",
    ):
        coordinator.prepare_research_task_relevance_proposal_action(
            task_id=task_id,
            executor_assertion={
                "model_provider_label": "Anthropic",
                "model_name_label": "Claude Opus 5",
                "host_client_label": "Claude Code",
            },
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 13
    assert state.pending_action_intent is None
    assert set(request_root.glob("*.json")) == request_files_before
    assert coordinator.inspect(task_id=task_id)["status"] == (
        "READY_FOR_RELEVANCE_PROPOSAL"
    )
    assert factory.client.calls == network_calls


@pytest.mark.parametrize("drift_point", ["before_prepare", "before_adopt"])
def test_mapper_registry_drift_invalidates_inflight_model_authority(
    tmp_path: Path,
    drift_point: str,
) -> None:
    task_id = f"m4i-mapper-drift-{drift_point}"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    network_calls = list(factory.client.calls)

    prepared = None
    if drift_point == "before_adopt":
        prepared = coordinator.prepare_research_task_relevance_proposal_action(
            task_id=task_id,
            executor_assertion=_proposal_executor(),
        )
    _drift_relevance_mapper_identity(coordinator)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="RELEVANCE_RUNTIME_IDENTITY_DRIFT_REQUIRES_NEW_TASK",
    ):
        if prepared is None:
            coordinator.prepare_research_task_relevance_proposal_action(
                task_id=task_id,
                executor_assertion=_proposal_executor(),
            )
        else:
            coordinator.record_research_task_relevance_proposal_result(
                task_id=task_id,
                proposal_output=_proposal_output(prepared),
                host_assertion=_proposal_host_assertion(),
            )

    state = coordinator._control.state(task_id)
    assert state.control_revision == (14 if prepared is not None else 13)
    assert (state.pending_action_intent is not None) is (prepared is not None)
    assert not list(
        (tmp_path / task_id / "workflows").rglob("relevance_proposal.json")
    )
    assert factory.client.calls == network_calls


def test_pending_proposal_prevents_release_cancellation(
    tmp_path: Path,
) -> None:
    task_id = "m4i-proposal-cancel-closed"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    network_calls = list(factory.client.calls)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="Consumed Relevance access cannot be cancelled",
    ):
        coordinator.cancel_research_task_relevance_model_access(
            task_id=task_id,
            cancellation=_cancellation(),
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 14
    assert state.pending_action_intent is not None
    assert not (tmp_path / task_id / "relevance" / "access_cancellations").exists()
    assert factory.client.calls == network_calls


def test_proposal_result_is_locally_checked_bundled_and_bound(
    tmp_path: Path,
) -> None:
    task_id = "m4i-proposal-adopt"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    prepared = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    proposal = _proposal_output(prepared)
    host_assertion = _proposal_host_assertion()
    network_calls = list(factory.client.calls)

    adopted = coordinator.record_research_task_relevance_proposal_result(
        task_id=task_id,
        proposal_output=proposal,
        host_assertion=host_assertion,
    )

    assert adopted["control_revision"] == 15
    assert adopted["status"] == "READY_FOR_RELEVANCE_SCIENTIFIC_REVIEW"
    assert adopted["next_action"] == "EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW"
    assert adopted["permissions"]["control_execute_relevance_scientific_review"] is True
    assert adopted["permissions"]["control_adopt_relevance_proposal"] is False
    delegated = adopted["delegated_state"]
    bundle = delegated["relevance_proposal_bundle"]
    assert bundle["stage_completion"] == {
        "RelevanceProposal": "PASS",
        "LocalDeterministicCheck": "PASS",
        "RelevanceScientificReview": "PENDING",
    }
    assert bundle["proposal_record_count"] == 1
    proposed_decision = proposal["records"][0]["decision"]
    assert bundle["decision_counts"][proposed_decision] == 1
    assert sum(bundle["decision_counts"].values()) == 1
    assert bundle["screening_executed"] is False
    assert bundle["can_enter_claim_direction"] is False
    assert bundle["can_enter_claim_ledger"] is False
    receipt = delegated["proposal_model_action_receipt"]
    assert receipt["schema_version"] == "0.3.0"
    assert receipt["child_result_id"] == bundle["relevance_proposal_bundle_id"]
    assert receipt["stage_receipts"][0]["stage_name"] == "RelevanceProposal"
    assert receipt["stage_receipts"][0]["identity_assurance"] == (
        "SELF_ASSERTED_HOST"
    )
    assert receipt["stage_receipts"][0]["runtime_verifiable_model_identity"] is False
    assert factory.client.calls == network_calls

    workflow_root = tmp_path / task_id / "workflows" / bundle["relevance_workflow_id"]
    assert (workflow_root / "relevance_proposal.json").is_file()
    assert (workflow_root / "deterministic_check.json").is_file()
    assert not (workflow_root / "scientific_review.json").exists()

    replay = coordinator.record_research_task_relevance_proposal_result(
        task_id=task_id,
        proposal_output=proposal,
        host_assertion=host_assertion,
    )
    assert replay == adopted == coordinator.inspect(task_id=task_id)
    assert coordinator._control.state(task_id).control_revision == 15
    assert factory.client.calls == network_calls


def test_proposal_result_rejects_unapproved_host_before_workflow_side_effect(
    tmp_path: Path,
) -> None:
    task_id = "m4i-proposal-adopt-unapproved"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    prepared = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    proposal = _proposal_output(prepared)
    proposal["model_provenance"] = {
        "provider": "Anthropic",
        "model": "Claude Opus 5",
        "mode": "CLAUDE_CODE_HOST",
        "reasoning_effort": "high",
    }
    network_calls = list(factory.client.calls)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="not the approved prepared executor",
    ):
        coordinator.record_research_task_relevance_proposal_result(
            task_id=task_id,
            proposal_output=proposal,
            host_assertion=_proposal_host_assertion(
                provider="Anthropic",
                model="Claude Opus 5",
                client="Claude Code",
            ),
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 14
    assert state.pending_action_intent is not None
    workflow_root = (
        tmp_path
        / task_id
        / "workflows"
        / str(prepared["context_packet"]["task_context"]["workflow_id"])
    )
    assert not (workflow_root / "relevance_proposal.json").exists()
    assert not (workflow_root / "deterministic_check.json").exists()
    assert factory.client.calls == network_calls


def test_proposal_result_recovers_persisted_bundle_without_model_or_network(
    tmp_path: Path,
) -> None:
    task_id = "m4i-proposal-adopt-recovery"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    prepared = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    proposal = _proposal_output(prepared)
    host_assertion = _proposal_host_assertion()
    network_calls = list(factory.client.calls)
    durable_store = RelevanceProposalBundleStore(tmp_path)
    coordinator._relevance_proposals = _PersistProposalThenFailOnce(
        durable_store
    )

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="simulated Proposal interruption",
    ):
        coordinator.record_research_task_relevance_proposal_result(
            task_id=task_id,
            proposal_output=proposal,
            host_assertion=host_assertion,
        )

    interrupted = coordinator._control.state(task_id)
    assert interrupted.control_revision == 14
    assert interrupted.pending_action_intent is not None
    assert list(
        (tmp_path / task_id / "relevance" / "proposal_bundles").glob(
            "relevance_proposal_bundle_*"
        )
    )
    coordinator._relevance_proposals = durable_store

    recovered = coordinator.record_research_task_relevance_proposal_result(
        task_id=task_id,
        proposal_output=proposal,
        host_assertion=host_assertion,
    )

    assert recovered["control_revision"] == 15
    assert recovered["status"] == "READY_FOR_RELEVANCE_SCIENTIFIC_REVIEW"
    assert coordinator._control.state(task_id).pending_action_intent is None
    assert factory.client.calls == network_calls


def test_blind_review_prepare_excludes_all_proposal_assessment_fields(
    tmp_path: Path,
) -> None:
    task_id = "m4i-blind-review-prepare"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    proposal_prepared = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    proposal = _proposal_output(proposal_prepared)
    coordinator.record_research_task_relevance_proposal_result(
        task_id=task_id,
        proposal_output=proposal,
        host_assertion=_proposal_host_assertion(),
    )
    network_calls = list(factory.client.calls)

    prepared = coordinator.prepare_research_task_relevance_scientific_review_action(
        task_id=task_id,
        executor_assertion=_review_executor(),
    )

    assert prepared["schema_version"] == "0.3.0"
    assert prepared["control_revision"] == 16
    assert prepared["status"] == (
        "RELEVANCE_SCIENTIFIC_REVIEW_MODEL_RESULT_REQUIRED"
    )
    assert prepared["action_type"] == "EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW"
    assert prepared["expected_stage_names"] == ["RelevanceScientificReview"]
    assert prepared["blind_to_proposal"] is True
    assert prepared["no_network"] is True
    request = prepared["model_action_request"]
    assert request["expected_stage_names"] == ["RelevanceScientificReview"]
    assert request["action_predecessor_artifact"]["artifact_type"] == (
        "relevance_proposal_bundle_artifact_index"
    )
    assert len(request["preexisting_result_ids"]) == 1
    assert request["preexisting_result_ids"][0].startswith(
        "relevance_proposal_bundle_"
    )
    context = prepared["context_packet"]
    serialized_context = json.dumps(context, sort_keys=True)
    proposal_rationale = proposal["records"][0]["rationale"]
    assert proposal_rationale not in serialized_context
    assert "candidate_assessment" not in context
    assert "prior_model_assessments" in context["context_policy"]["excluded"]
    assert len(context["external_data"]["records"]) == 1
    assert factory.client.calls == network_calls

    inspected = coordinator.inspect(task_id=task_id)
    assert inspected["status"] == (
        "RELEVANCE_SCIENTIFIC_REVIEW_MODEL_RESULT_REQUIRED"
    )
    assert inspected["action_owner"] == "MODEL"
    assert inspected["permissions"][
        "control_adopt_relevance_scientific_review"
    ] is True
    assert inspected["permissions"]["control_execute_relevance_proposal"] is False
    assert not list(
        (tmp_path / task_id / "workflows").rglob("scientific_review.json")
    )

    replay = coordinator.prepare_research_task_relevance_scientific_review_action(
        task_id=task_id,
        executor_assertion=_review_executor(),
    )
    assert replay == prepared
    assert coordinator._control.state(task_id).control_revision == 16
    assert factory.client.calls == network_calls


def test_blind_review_result_is_mapped_bundled_and_kept_closed_downstream(
    tmp_path: Path,
) -> None:
    task_id = "m4i-blind-review-adopt"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    assessment = _blind_assessment(prepared)
    host_assertion = _review_host_assertion()
    network_calls = list(factory.client.calls)

    adopted = (
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=assessment,
            host_assertion=host_assertion,
        )
    )

    assert adopted["control_revision"] == 17
    assert adopted["status"] == "RELEVANCE_RESULT_DECISION_REQUIRED"
    assert adopted["next_action"] == "DECIDE_RELEVANCE_RESULT"
    assert adopted["action_owner"] == "RESEARCHER"
    assert adopted["automatic_action_allowed"] is False
    assert adopted["permissions"]["control_decide_relevance_result"] is True
    delegated = adopted["delegated_state"]
    result = delegated["relevance_result_bundle"]
    assert result["status"] == "APPROVED"
    assert result["actual_independence_assurance"] == (
        "DISTINCT_MODEL_FAMILY_SELF_ASSERTED"
    )
    assert result["stage_completion"] == {
        "RelevanceProposal": "PASS",
        "LocalDeterministicCheck": "PASS",
        "RelevanceScientificReview": "PASS",
        "TerminalManifest": "PASS",
    }
    assert sum(
        result["counts"][key]
        for key in (
            "relevant",
            "not_relevant",
            "insufficient_abstract",
            "blocked",
        )
    ) == 1
    assert result["screening_executed"] is True
    assert result["can_enter_claim_direction"] is False
    assert result["can_enter_claim_ledger"] is False
    assert delegated["can_enter_claim_direction"] is False
    assert delegated["can_enter_claim_ledger"] is False
    receipt = delegated["review_model_action_receipt"]
    assert receipt["independence_predecessor"] == {
        "model_provider_label": "OpenAI",
        "model_name_label": "GPT-5.6",
        "host_client_label": "Codex",
        "host_session_label_sha256": "9" * 64,
    }
    assert receipt["required_independence_minimum"] == (
        "DISTINCT_SESSION_SELF_ASSERTED"
    )
    assert receipt["stage_receipts"][0]["independence_assurance"] == (
        "DISTINCT_MODEL_FAMILY_SELF_ASSERTED"
    )
    assert factory.client.calls == network_calls

    workflow_root = (
        tmp_path / task_id / "workflows" / result["relevance_workflow_id"]
    )
    assert (workflow_root / "relevance_blind_scientific_assessment.json").is_file()
    assert (workflow_root / "scientific_review.json").is_file()
    assert list(
        (tmp_path / task_id / "relevance" / "result_bundles").glob(
            "relevance_result_bundle_*"
        )
    )

    replay = (
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=assessment,
            host_assertion=host_assertion,
        )
    )
    assert replay == adopted == coordinator.inspect(task_id=task_id)
    assert coordinator._control.state(task_id).control_revision == 17
    assert factory.client.calls == network_calls


def test_blind_review_rejects_same_session_before_workflow_side_effect(
    tmp_path: Path,
) -> None:
    task_id = "m4i-blind-review-same-session"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    network_calls = list(factory.client.calls)
    workflow_id = str(prepared["context_packet"]["task_context"]["workflow_id"])
    workflow_root = tmp_path / task_id / "workflows" / workflow_id

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="independence minimum",
    ):
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=_blind_assessment(prepared),
            host_assertion=_review_host_assertion(session_sha256="9" * 64),
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 16
    assert state.pending_action_intent is not None
    assert not (workflow_root / "relevance_blind_scientific_assessment.json").exists()
    assert not (workflow_root / "scientific_review.json").exists()
    assert not (tmp_path / task_id / "relevance" / "result_bundles").exists()
    assert factory.client.calls == network_calls


def test_invalid_blind_review_is_rejected_before_workflow_side_effect(
    tmp_path: Path,
) -> None:
    task_id = "m4i-blind-review-invalid"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    assessment = _blind_assessment(prepared)
    record = assessment["records"][0]
    assert isinstance(record, dict)
    record["decision"] = "RELEVANT"
    record["evidence_spans"] = ["fabricated non-verbatim evidence span"]
    network_calls = list(factory.client.calls)
    workflow_id = str(prepared["context_packet"]["task_context"]["workflow_id"])
    workflow_root = tmp_path / task_id / "workflows" / workflow_id

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="verbatim abstract substrings",
    ):
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=assessment,
            host_assertion=_review_host_assertion(),
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 16
    assert state.pending_action_intent is not None
    assert not (workflow_root / "relevance_blind_scientific_assessment.json").exists()
    assert not (workflow_root / "scientific_review.json").exists()
    assert not (tmp_path / task_id / "relevance" / "result_bundles").exists()
    assert factory.client.calls == network_calls


def test_blind_review_recovers_persisted_result_without_model_or_network(
    tmp_path: Path,
) -> None:
    task_id = "m4i-blind-review-recovery"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    assessment = _blind_assessment(prepared)
    host_assertion = _review_host_assertion()
    network_calls = list(factory.client.calls)
    durable_store = RelevanceResultBundleStore(tmp_path)
    coordinator._relevance_results = _PersistResultThenFailOnce(durable_store)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="simulated result interruption",
    ):
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=assessment,
            host_assertion=host_assertion,
        )

    interrupted = coordinator._control.state(task_id)
    assert interrupted.control_revision == 16
    assert interrupted.pending_action_intent is not None
    assert list(
        (tmp_path / task_id / "relevance" / "result_bundles").glob(
            "relevance_result_bundle_*"
        )
    )
    coordinator._relevance_results = durable_store

    recovered = (
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=assessment,
            host_assertion=host_assertion,
        )
    )

    assert recovered["control_revision"] == 17
    assert recovered["status"] == "RELEVANCE_RESULT_DECISION_REQUIRED"
    assert coordinator._control.state(task_id).pending_action_intent is None
    assert factory.client.calls == network_calls


def test_researcher_accepts_exact_result_opens_only_local_claim_entry_preparation(
    tmp_path: Path,
) -> None:
    task_id = "m4i-result-accept"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    coordinator.record_research_task_relevance_scientific_review_result(
        task_id=task_id,
        blind_assessment_output=_blind_assessment(prepared),
        host_assertion=_review_host_assertion(),
    )
    decision_input = _result_decision("ACCEPT")
    network_calls = list(factory.client.calls)

    accepted = coordinator.decide_research_task_relevance_result(
        task_id=task_id,
        researcher_decision=decision_input,
    )

    assert accepted["control_revision"] == 19
    assert accepted["status"] == "RELEVANCE_RESULT_ACCEPTED"
    assert accepted["next_action"] == "PREPARE_EXPLICIT_CLAIM_ENTRY"
    assert accepted["action_owner"] == "RUNTIME"
    assert accepted["permissions"]["control_prepare_explicit_claim_entry"] is True
    assert sum(accepted["permissions"].values()) == 1
    delegated = accepted["delegated_state"]
    assert delegated["result_accepted"] is True
    assert delegated["explicit_claim_entry_prepared"] is False
    assert delegated["relevance_result_decision"]["action"] == "ACCEPT"
    assert delegated["can_enter_claim_direction"] is False
    assert delegated["can_enter_claim_ledger"] is False
    assert factory.client.calls == network_calls

    replay = coordinator.decide_research_task_relevance_result(
        task_id=task_id,
        researcher_decision=decision_input,
    )
    assert replay == accepted == coordinator.inspect(task_id=task_id)
    assert coordinator._control.state(task_id).control_revision == 19
    assert factory.client.calls == network_calls


@pytest.mark.parametrize(
    "tamper_target",
    ["review_receipt", "screening_manifest", "scientific_review"],
)
def test_result_decision_rejects_tampered_review_chain_before_intent(
    tmp_path: Path,
    tamper_target: str,
) -> None:
    task_id = f"m4i-result-tamper-{tamper_target}"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    adopted = (
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=_blind_assessment(prepared),
            host_assertion=_review_host_assertion(),
        )
    )
    delegated = adopted["delegated_state"]
    result = delegated["relevance_result_bundle"]
    artifact = {
        "review_receipt": delegated["review_model_action_receipt_artifact"],
        "screening_manifest": result["screening_manifest_artifact"],
        "scientific_review": result["scientific_review_artifact"],
    }[tamper_target]
    path = tmp_path / str(artifact["relative_path"])
    path.write_bytes(b"{}")
    network_calls = list(factory.client.calls)

    with pytest.raises(ResearchTaskCoordinatorActionError):
        coordinator.decide_research_task_relevance_result(
            task_id=task_id,
            researcher_decision=_result_decision("ACCEPT"),
        )

    if tamper_target != "review_receipt":
        state = coordinator._control.state(task_id)
        assert state.control_revision == 17
        assert state.pending_action_intent is None
    assert not (tmp_path / task_id / "relevance" / "result_decisions").exists()
    assert factory.client.calls == network_calls


def test_blocked_result_cannot_be_accepted_but_can_be_rejected(
    tmp_path: Path,
) -> None:
    task_id = "m4i-result-blocked"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    assessment = _blind_assessment(prepared)
    record = assessment["records"][0]
    assert isinstance(record, dict)
    record["status"] = "UNRESOLVED_BLOCK"
    record["decision"] = None
    record["rationale"] = "The blind reviewer could not resolve this record."
    record["evidence_spans"] = []
    adopted = (
        coordinator.record_research_task_relevance_scientific_review_result(
            task_id=task_id,
            blind_assessment_output=assessment,
            host_assertion=_review_host_assertion(),
        )
    )
    assert adopted["delegated_state"]["relevance_result_bundle"]["status"] == (
        "BLOCKED"
    )
    network_calls = list(factory.client.calls)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="cannot be accepted",
    ):
        coordinator.decide_research_task_relevance_result(
            task_id=task_id,
            researcher_decision=_result_decision("ACCEPT"),
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 17
    assert state.pending_action_intent is None

    rejected = coordinator.decide_research_task_relevance_result(
        task_id=task_id,
        researcher_decision=_result_decision("REJECT"),
    )
    assert rejected["control_revision"] == 19
    assert rejected["status"] == "RELEVANCE_RESULT_REJECTED"
    assert rejected["delegated_state"]["result_accepted"] is False
    assert all(not value for value in rejected["permissions"].values())
    assert factory.client.calls == network_calls


def test_result_decision_recovers_persisted_authority_without_reexecution(
    tmp_path: Path,
) -> None:
    task_id = "m4i-result-decision-recovery"
    coordinator, factory, prepared = _prepared_blind_review(tmp_path, task_id)
    coordinator.record_research_task_relevance_scientific_review_result(
        task_id=task_id,
        blind_assessment_output=_blind_assessment(prepared),
        host_assertion=_review_host_assertion(),
    )
    decision_input = _result_decision("ACCEPT")
    network_calls = list(factory.client.calls)
    durable_store = RelevanceResultResearcherDecisionStore(tmp_path)
    coordinator._relevance_result_decisions = (
        _PersistResultDecisionThenFailOnce(durable_store)
    )

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="simulated result decision interruption",
    ):
        coordinator.decide_research_task_relevance_result(
            task_id=task_id,
            researcher_decision=decision_input,
        )

    interrupted = coordinator._control.state(task_id)
    assert interrupted.control_revision == 18
    assert interrupted.pending_action_intent is not None
    assert coordinator.inspect(task_id=task_id)["status"] == (
        "RELEVANCE_RESULT_DECISION_RECOVERY_REQUIRED"
    )
    coordinator._relevance_result_decisions = durable_store

    recovered = coordinator.decide_research_task_relevance_result(
        task_id=task_id,
        researcher_decision=decision_input,
    )

    assert recovered["control_revision"] == 19
    assert recovered["status"] == "RELEVANCE_RESULT_ACCEPTED"
    assert coordinator._control.state(task_id).pending_action_intent is None
    assert factory.client.calls == network_calls


def test_blind_review_prepare_rejects_off_allowlist_before_intent(
    tmp_path: Path,
) -> None:
    task_id = "m4i-blind-review-off-allowlist"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    proposal_prepared = coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    coordinator.record_research_task_relevance_proposal_result(
        task_id=task_id,
        proposal_output=_proposal_output(proposal_prepared),
        host_assertion=_proposal_host_assertion(),
    )
    network_calls = list(factory.client.calls)
    request_root = tmp_path / task_id / "model_actions" / "requests"
    request_files_before = set(request_root.glob("*.json"))

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="RELEVANCE_STAGE_EXECUTOR_NOT_APPROVED",
    ):
        coordinator.prepare_research_task_relevance_scientific_review_action(
            task_id=task_id,
            executor_assertion=_proposal_executor(),
        )

    state = coordinator._control.state(task_id)
    assert state.control_revision == 15
    assert state.pending_action_intent is None
    assert set(request_root.glob("*.json")) == request_files_before
    assert coordinator.inspect(task_id=task_id)["status"] == (
        "READY_FOR_RELEVANCE_SCIENTIFIC_REVIEW"
    )
    assert factory.client.calls == network_calls


@pytest.mark.parametrize("stage", ["proposal", "review"])
def test_pending_host_action_can_be_hard_blocked_without_fake_receipt(
    tmp_path: Path,
    stage: str,
) -> None:
    task_id = f"m4i-hard-block-{stage}"
    if stage == "proposal":
        coordinator, factory = _coordinator(tmp_path, task_id=task_id)
        coordinator.prepare_research_task_relevance_entry(task_id=task_id)
        coordinator.decide_research_task_relevance_model_access(
            task_id=task_id,
            researcher_decision=_access_decision("APPROVE"),
        )
        coordinator.prepare_research_task_relevance_proposal_action(
            task_id=task_id,
            executor_assertion=_proposal_executor(),
        )
        expected_action = ControlAction.EXECUTE_RELEVANCE_PROPOSAL.value
        expected_revision = 15
    else:
        coordinator, factory, _ = _prepared_blind_review(tmp_path, task_id)
        expected_action = (
            ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW.value
        )
        expected_revision = 17
    network_calls = list(factory.client.calls)
    pending = coordinator.inspect(task_id=task_id)
    assert pending["permissions"][
        "control_record_relevance_attempt_failure"
    ] is True

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="authority is stale",
    ):
        _record_failure(
            coordinator,
            task_id=task_id,
            expected_control_revision=(pending["control_revision"] - 1),
        )
    assert coordinator._control.state(task_id).pending_action_intent is not None
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="action key is stale",
    ):
        _record_failure(
            coordinator,
            task_id=task_id,
            expected_action_key_sha256="0" * 64,
        )
    if stage == "proposal":
        invalid_reason = _failure_report()
        invalid_reason["failure_reason"] = ["not", "a", "string"]
        with pytest.raises(
            ResearchTaskCoordinatorActionError,
            match="invalid fields",
        ):
            _record_failure(
                coordinator,
                task_id=task_id,
                report=invalid_reason,
            )

    blocked = _record_failure(coordinator, task_id=task_id)

    assert blocked["control_revision"] == expected_revision
    assert blocked["status"] == "RELEVANCE_ATTEMPT_HARD_BLOCKED"
    assert blocked["next_action"] == "NONE"
    assert blocked["action_owner"] == "NONE"
    assert all(not value for value in blocked["permissions"].values())
    terminal = blocked["delegated_state"][
        "relevance_attempt_failure_terminal"
    ]
    assert terminal["source_action_type"] == expected_action
    assert terminal["failure_code"] == (
        "RELEVANCE_HOST_ACTION_UNRECOVERABLE"
    )
    assert terminal["retry_same_task"] is False
    assert terminal["requires_new_task"] is True
    assert terminal["can_enter_claim_direction"] is False
    assert terminal["can_enter_claim_ledger"] is False
    assert (terminal["relevance_proposal_bundle_id"] is None) is (
        stage == "proposal"
    )
    state = coordinator._control.state(task_id)
    assert state.pending_action_intent is None
    assert state.events[-1].child_result_type == (
        "relevance_attempt_failure_terminal"
    )
    assert state.events[-1].model_action_receipt_artifact is None

    replay = _record_failure(coordinator, task_id=task_id)
    assert replay == blocked == coordinator.inspect(task_id=task_id)
    assert coordinator._control.state(task_id).control_revision == (
        expected_revision
    )
    conflicting = _failure_report("CONFLICTING_BYTES")
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="differs from this replay",
    ):
        _record_failure(coordinator, task_id=task_id, report=conflicting)
    if stage == "proposal":
        with pytest.raises(
            ResearchTaskCoordinatorActionError,
            match="hard-blocked and requires a new task",
        ):
            coordinator.prepare_research_task_relevance_scientific_review_action(
                task_id=task_id,
                executor_assertion=_review_executor(),
            )
    else:
        with pytest.raises(
            ResearchTaskCoordinatorActionError,
            match="hard-blocked and requires a new task",
        ):
            coordinator.decide_research_task_relevance_result(
                task_id=task_id,
                researcher_decision=_result_decision("REJECT"),
            )
    assert coordinator._control.state(task_id).control_revision == (
        expected_revision
    )
    assert factory.client.calls == network_calls


def test_failure_terminal_requires_one_pending_host_action(
    tmp_path: Path,
) -> None:
    task_id = "m4i-hard-block-without-host-intent"
    coordinator, _ = _coordinator(tmp_path, task_id=task_id)
    state = coordinator._control.state(task_id)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="pending Relevance Host action is required",
    ):
        coordinator.record_research_task_relevance_attempt_failure(
            task_id=task_id,
            expected_control_revision=state.control_revision,
            expected_action_key_sha256="0" * 64,
            failure_report=_failure_report(),
        )

    assert coordinator._control.state(task_id).control_revision == (
        state.control_revision
    )
    assert not (tmp_path / task_id / "relevance" / "failure_terminals").exists()


def test_failure_terminal_recovers_persisted_child_after_interruption(
    tmp_path: Path,
) -> None:
    task_id = "m4i-hard-block-recovery"
    coordinator, factory = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    network_calls = list(factory.client.calls)
    durable = RelevanceAttemptFailureTerminalStore(tmp_path)
    coordinator._relevance_failure_terminals = _PersistFailureThenFailOnce(
        durable
    )

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="simulated failure-terminal interruption",
    ):
        _record_failure(coordinator, task_id=task_id)

    interrupted = coordinator._control.state(task_id)
    assert interrupted.control_revision == 14
    assert interrupted.pending_action_intent is not None
    assert list(
        (tmp_path / task_id / "relevance" / "failure_terminals").rglob(
            "relevance_attempt_failure_terminal.json"
        )
    )
    coordinator._relevance_failure_terminals = durable

    recovered = _record_failure(coordinator, task_id=task_id)

    assert recovered["control_revision"] == 15
    assert recovered["status"] == "RELEVANCE_ATTEMPT_HARD_BLOCKED"
    assert coordinator._control.state(task_id).pending_action_intent is None
    assert factory.client.calls == network_calls


def test_tampered_failure_terminal_blocks_inspection(
    tmp_path: Path,
) -> None:
    task_id = "m4i-hard-block-tamper"
    coordinator, _ = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    coordinator.decide_research_task_relevance_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    coordinator.prepare_research_task_relevance_proposal_action(
        task_id=task_id,
        executor_assertion=_proposal_executor(),
    )
    blocked = _record_failure(coordinator, task_id=task_id)
    artifact = blocked["delegated_state"][
        "relevance_attempt_failure_terminal_artifact"
    ]
    path = tmp_path / str(artifact["relative_path"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["failure_reason"] = "Tampered after terminal binding."
    path.write_text(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ResearchTaskControlStoreError,
        match="Child Artifact failed integrity check",
    ):
        coordinator.inspect(task_id=task_id)


def test_entry_projection_closes_after_runtime_identity_drift(
    tmp_path: Path,
) -> None:
    task_id = "m4i-entry-projection-drift"
    coordinator, _ = _coordinator(tmp_path, task_id=task_id)
    coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    _drift_relevance_mapper_identity(coordinator)

    inspected = coordinator.inspect(task_id=task_id)

    assert inspected["status"] == "BLOCKED"
    assert inspected["next_action"] == "NONE"
    assert inspected["blockers"][0]["code"] == (
        "RELEVANCE_AUTHORITY_UNTRUSTED"
    )
    assert all(not value for value in inspected["permissions"].values())


def test_relevance_receipt_accepts_conservative_independence_declaration(
    tmp_path: Path,
) -> None:
    task_id = "m4i-review-conservative-independence"
    coordinator, _, prepared = _prepared_blind_review(tmp_path, task_id)
    state = coordinator._control.state(task_id)
    intent = state.pending_action_intent
    assert intent is not None
    proposal_binding = coordinator._bindings_by_action(state)[
        ControlAction.EXECUTE_RELEVANCE_PROPOSAL
    ]
    proposal = RelevanceProposalBundleStore(tmp_path).load(
        task_id=task_id,
        bundle_id=str(proposal_binding.child_result_id),
    )
    child_id = "relevance_result_bundle_0123456789abcdef"
    child_artifact = _child_artifact(
        tmp_path,
        task_id=task_id,
        filename="conservative-result-index.json",
        artifact_type="relevance_result_bundle_artifact_index",
        payload={
            "task_id": task_id,
            "relevance_result_bundle_id": child_id,
        },
    )
    request = prepared["model_action_request"]
    request_artifact = prepared["model_action_request_artifact"]
    assert isinstance(request, dict)
    assert isinstance(request_artifact, dict)
    stage_receipt = {
        **_review_host_assertion(),
        "source_payload_sha256": request["context_payload_sha256"],
        "predecessor_result_sha256": None,
        "structured_result_sha256": child_artifact["sha256"],
        "independence_assurance": "DISTINCT_SESSION_SELF_ASSERTED",
    }

    receipt = build_model_action_receipt(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=intent,
        child_result_type="relevance_result_bundle",
        child_result_id=child_id,
        child_artifact=child_artifact,
        stage_receipts=(stage_receipt,),
        independence_predecessor=(
            proposal.bundle.proposal_host_assertion
        ),
    )

    assert receipt["stage_receipts"][0]["independence_assurance"] == (
        "DISTINCT_SESSION_SELF_ASSERTED"
    )
