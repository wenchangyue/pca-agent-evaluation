"""Task budget records in the native Coordinator event chain and task lock.

No access grant is manufactured here. The future task entry must verify its
TaskBoundary before using this adapter with a live provider. Existing contracts
and frozen task files are not migrated or rewritten.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.coordinator.model_budget_receipts import (
    reserve_provider_request,
    settle_provider_call,
)
from pca_research_agent.coordinator.models import ControlAction, ControlEventKind
from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
    _normalize_text,
)
from pca_research_agent.coordinator.task_boundary_confirmation import (
    confirm_packet,
    envelope_from_packet,
    prepare_confirmation_packet,
    validate_confirmation,
)
from pca_research_agent.coordinator.task_completion_actions import (
    CLAIM_GATED_COORDINATOR_CONTRACT_VERSION,
)
from pca_research_agent.coordinator.task_literature_admission import (
    derive_admission,
    validate_admission_request,
)
from pca_research_agent.coordinator.task_network_contract import (
    assert_network_open,
    revalidate_case_response,
    validate_network_receipt,
    validate_network_request,
)
from pca_research_agent.providers.openai_responses import ProviderCallStore
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.model_budget import TaskModelBudget, TaskModelEnvelope
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

_BIND = ControlAction.BIND_TASK_MODEL_ENVELOPE
_CALL = ControlAction.EXECUTE_TASK_MODEL_CALL
_BOUNDARY = ControlAction.CONFIRM_TASK_BOUNDARY
_NETWORK = ControlAction.EXECUTE_TASK_NETWORK_CALL
_ADMISSION = ControlAction.BIND_TASK_LITERATURE_ADMISSION
_OUTCOME = ControlAction.BIND_TASK_LITERATURE_OUTCOME


def _bytes(value):
    return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid budget Artifact")


def _sha(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _plain(value):
    return json.loads(_bytes(value))


class TaskBudgetControlStore(ResearchTaskControlStore):
    """Reuse native session/event files, hash checking, child checks and locking."""

    _supports_task_budget = True

    def __init__(self, runs_root: Path, **kwargs):
        super().__init__(runs_root, **kwargs)
        self._providers = ProviderCallStore(runs_root)
        self._budget_schema = resource_root() / "schemas/claim_gated_control_event.schema.json"

    def start_session(self, **kwargs):
        version = kwargs.pop("coordinator_contract_version", CLAIM_GATED_COORDINATOR_CONTRACT_VERSION)
        if version != CLAIM_GATED_COORDINATOR_CONTRACT_VERSION:
            raise ValueError("Budget adapter cannot create or migrate a legacy session")
        return super().start_session(coordinator_contract_version=version, **kwargs)

    def transaction(self, *args, **kwargs):
        raise ResearchTaskControlStoreError("Use budget operations, not legacy action transactions")

    def _validate_event_schema(self, payload):
        if payload.get("schema_version") != "12.0.0":
            return super()._validate_event_schema(payload)
        schema = json.loads(self._budget_schema.read_text())
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)

    def _validate_event_sequence(self, events, session):
        self._project(events, session)

    def _project(self, events, session):
        if session.coordinator_contract_version != CLAIM_GATED_COORDINATOR_CONTRACT_VERSION:
            raise ValueError("Budget adapter requires its own native contract")
        if not events or events[0].event_kind is not ControlEventKind.SESSION_STARTED:
            raise ValueError("Missing native session start")
        expected_session = artifact_reference(
            artifact_type="research_task_control_session",
            relative_path=self._session_path(session.task_id).relative_to(self._runs_root).as_posix(),
            content=_bytes(session.to_dict()),
        )
        if events[0].session_artifact != expected_session:
            raise ValueError("Session Artifact mismatch")
        budget = None
        pending = None
        confirmed = None
        confirmation_ref = None
        network_rows = []
        model_rows = []
        admissions = set()
        admission_sources = {}
        outcomes = {}
        search_successors = []
        for event in events[1:]:
            if event.schema_version != "12.0.0" or event.action_type not in {_BIND, _CALL, _BOUNDARY, _NETWORK, _ADMISSION, _OUTCOME}:
                raise ValueError("Legacy or unknown action in budget task")
            request_ref = event.model_action_request_artifact
            request = self._verify_child_artifact(request_ref, task_id=session.task_id)
            versions = {"1.0.0", "1.1.0"} if event.action_type in {_NETWORK, _OUTCOME} else {"1.0.0"}
            if request.get("task_id") != session.task_id or request.get("schema_version") not in versions:
                raise ValueError("Budget request identity mismatch")
            expected_key = _sha({"session": session.control_session_id,
                                 "action": event.action_type.value, "request": request_ref["sha256"]})
            if (event.action_key_sha256 != expected_key
                    or event.payload_sha256 != request_ref["sha256"]
                    or event.provider_config_identity_sha256 is not None
                    or event.model_executor_identity_sha256 is not None
                    or event.child_attempt_label is not None
                    or event.decision_recorded_at_utc is not None
                    or event.session_artifact is not None):
                raise ValueError("Budget control binding mismatch")
            if event.event_kind is ControlEventKind.ACTION_INTENT:
                if (pending is not None or event.source_action_intent_event_id is not None
                        or event.child_artifact is not None or event.child_result_id is not None
                        or event.child_result_type is not None
                        or event.model_action_receipt_artifact is not None):
                    raise ValueError("Invalid or parallel budget intent")
                if event.action_type is _BOUNDARY:
                    if confirmed is not None or budget is not None or events.index(event) != 1:
                        raise ValueError("Boundary confirmation must precede model accounting")
                    if set(request) != {"schema_version", "task_id", "confirmation"}:
                        raise ValueError("Invalid boundary confirmation request")
                    validate_confirmation(request["confirmation"], runs_root=self._runs_root)
                    if request["confirmation"]["task_id"] != session.task_id:
                        raise ValueError("Cross-task boundary confirmation")
                    raw = request["confirmation"]["packet"]["front_door"]["dispatch"]["raw_text"]
                    if _normalize_text(raw) != session.normalized_request:
                        raise ValueError("Boundary differs from the native session question")
                elif event.action_type is _BIND:
                    if request.get("kind") == "SEARCH_SUCCESSOR":
                        from pca_research_agent.coordinator.search_successor import (
                            validate_successor,
                        )

                        if request_ref["artifact_type"] != "task_search_successor":
                            raise ValueError("Wrong search successor Artifact type")
                        successor = validate_successor(request, task_id=session.task_id,
                            confirmation=confirmed, budget=budget, rows=network_rows,
                            prior=search_successors)
                        pending = (event, request)
                        continue
                    if request.get("kind") == "ONE_RETRY_AMENDMENT":
                        from copy import deepcopy

                        if (set(request) != {"schema_version", "task_id", "kind", "failed_receipt_sha256", "researcher_id", "approval"}
                                or request_ref["artifact_type"] != "task_retry_amendment"
                                or not isinstance(request["researcher_id"], str) or not request["researcher_id"].strip()
                                or not isinstance(request["approval"], str) or not request["approval"].strip()
                                or budget is None):
                            raise ValueError("Invalid explicit retry amendment")
                        deepcopy(budget).authorize_one_retry(failed_receipt_sha256=request["failed_receipt_sha256"])
                        pending = (event, request)
                        continue
                    if budget is not None:
                        raise ValueError("Envelope can only bind once, before any model call")
                    if set(request) != {"schema_version", "task_id", "envelope"}:
                        raise ValueError("Invalid envelope request")
                    values = dict(request["envelope"])
                    values["stages"] = tuple(values["stages"])
                    candidate = TaskModelEnvelope(**values)
                    if candidate.task_id != session.task_id:
                        raise ValueError("Cross-task envelope")
                    if confirmed is not None and candidate != envelope_from_packet(confirmed["packet"]):
                        raise ValueError("Envelope differs from researcher-confirmed packet")
                elif event.action_type is _ADMISSION:
                    if request_ref["artifact_type"] != "task_literature_admission":
                        raise ValueError("Literature admission has the wrong Artifact type")
                    validate_admission_request(
                        root=self._runs_root, task_id=session.task_id, confirmation=confirmed,
                        budget=budget, network_rows=network_rows, request=request,
                    )
                    if request["evidence_manifest_id"] in admissions:
                        raise ValueError("Search admission cannot be replaced or repeated")
                elif event.action_type is _OUTCOME:
                    from pca_research_agent.coordinator.task_outcome_binding import (
                        validate_outcome_request,
                    )

                    if request_ref["artifact_type"] != "task_literature_outcome":
                        raise ValueError("Task outcome has the wrong Artifact type")
                    validate_outcome_request(
                        self, task_id=session.task_id, request=request, admissions=admission_sources,
                        confirmation=confirmed, confirmation_ref=confirmation_ref, budget=budget,
                        model_rows=model_rows, prior_outcomes=outcomes, network_rows=network_rows,
                    )
                elif event.action_type is _NETWORK:
                    if request.get("kind") == "PUBMED_CASE_REVALIDATION":
                        if request_ref["artifact_type"] != "task_query_revalidation_request":
                            raise ValueError("Revalidation intent has wrong Artifact type")
                        revalidate_case_response(request, network_rows,
                            confirmed["packet"]["front_door"]["task_boundary"])
                        pending = (event, request)
                        continue
                    if request_ref["artifact_type"] != "task_network_request":
                        raise ValueError("Network intent has the wrong Artifact type")
                    validate_network_request(
                        root=self._runs_root, task_id=session.task_id, confirmation=confirmed,
                        budget=budget, request=request, rows=network_rows, successors=search_successors,
                    )
                    network_rows.append({"request": request, "result": None, "receipt_sha256": None})
                else:
                    if budget is None or set(request) != {"schema_version", "task_id", "request", "reservation"}:
                        raise ValueError("Model intent requires a bound envelope")
                    assert_network_open(network_rows, budget.envelope.max_attempts)
                    actual = reserve_provider_request(
                        budget, request["request"],
                        input_token_ceiling=request["reservation"]["input_token_ceiling"],
                        work_unit_id=request["reservation"]["work_unit_id"],
                    )
                    if _plain(asdict(actual)) != request["reservation"]:
                        raise ValueError("Reservation differs from verified history")
                    model_rows.append({"request": request["request"], "reservation": request["reservation"],
                                       "settlement": None, "receipt_artifact": None})
                pending = (event, request)
            elif event.event_kind is ControlEventKind.ACTION_BINDING:
                if pending is None:
                    raise ValueError("Budget binding without an intent")
                intent, source = pending
                if (event.action_type != intent.action_type
                        or event.source_action_intent_event_id != intent.event_id
                        or request_ref != intent.model_action_request_artifact):
                    raise ValueError("Binding targets a different intent")
                result = self._verify_child_artifact(event.child_artifact, task_id=session.task_id)
                if (event.child_result_type != event.child_artifact["artifact_type"]
                        or event.child_result_id != "budget_" + event.child_artifact["sha256"][:16]):
                    raise ValueError("Budget child identity mismatch")
                if event.action_type is _BOUNDARY:
                    if event.child_artifact != request_ref or event.model_action_receipt_artifact is not None:
                        raise ValueError("Boundary binding differs from its request")
                    confirmed = source["confirmation"]
                    confirmation_ref = event.child_artifact
                elif event.action_type is _BIND:
                    if event.child_artifact != request_ref or event.model_action_receipt_artifact is not None:
                        raise ValueError("Envelope binding differs from its request")
                    if source.get("kind") == "SEARCH_SUCCESSOR":
                        search_successors.append({**successor, "authorization_sha256": request_ref["sha256"]})
                    elif source.get("kind") == "ONE_RETRY_AMENDMENT":
                        budget.authorize_one_retry(failed_receipt_sha256=source["failed_receipt_sha256"])
                    else:
                        budget = TaskModelBudget(candidate)
                elif event.action_type is _ADMISSION:
                    if event.child_artifact != request_ref or event.model_action_receipt_artifact is not None:
                        raise ValueError("Literature admission binding differs from its request")
                    admissions.add(source["evidence_manifest_id"])
                    admission_sources[event.child_artifact["sha256"]] = (event.child_artifact, source)
                elif event.action_type is _OUTCOME:
                    if event.child_artifact != request_ref or event.model_action_receipt_artifact is not None:
                        raise ValueError("Task outcome binding differs from its request")
                    outcomes[(source["outcome"]["plan_id"], source["outcome"]["question_node_id"])] = event.child_artifact
                elif event.action_type is _NETWORK:
                    if event.child_artifact["artifact_type"] != "task_network_receipt":
                        raise ValueError("Network response has the wrong Artifact type")
                    if source.get("kind") == "PUBMED_CASE_REVALIDATION":
                        expected = revalidate_case_response(source, network_rows,
                            confirmed["packet"]["front_door"]["task_boundary"])
                        if _sha(result) != _sha(expected):
                            raise ValueError("Revalidation differs from original response")
                    else:
                        if result.get("schema_version") != "1.0.0":
                            raise ValueError("Fresh HTTP receipt cannot impersonate revalidation")
                        validate_network_receipt(
                            source, confirmed["packet"]["front_door"]["task_boundary"], result,
                            rows=network_rows[:-1],
                        )
                    if event.model_action_receipt_artifact != event.child_artifact:
                        raise ValueError("Network receipt binding mismatch")
                    network_rows[-1]["result"] = result
                    network_rows[-1]["receipt_sha256"] = event.child_artifact["sha256"]
                else:
                    if result.get("kind") == "INVALID_OUTPUT_RESOLUTION":
                        if (set(result) != {"schema_version", "kind", "task_id", "call_id", "operator_id",
                                           "diagnostic_artifact", "settlement"}
                                or result["schema_version"] != "2.0.0"
                                or result["task_id"] != session.task_id
                                or result["call_id"] != source["request"]["call_id"]
                                or not isinstance(result["operator_id"], str) or not result["operator_id"].strip()
                                or event.model_action_receipt_artifact != result["diagnostic_artifact"]):
                            raise ValueError("Invalid output resolution identity")
                        usage = self._invalid_output_usage(session.task_id, source["request"], result["diagnostic_artifact"])
                        actual = budget.settle(reservation_sha256=budget.pending.sha256,
                            receipt_sha256=result["diagnostic_artifact"]["sha256"],
                            input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                            cost_usd=None, outcome="FAILED")
                        if _plain(asdict(actual)) != result["settlement"]:
                            raise ValueError("Invalid failed-output accounting")
                        model_rows[-1]["settlement"] = result["settlement"]
                        model_rows[-1]["receipt_artifact"] = result["diagnostic_artifact"]
                        pending = None
                        continue
                    if result.get("schema_version") == "2.0.0" and result.get("kind") == "SCHEMA_REJECTION_RESOLUTION":
                        expected_keys = {"schema_version", "kind", "task_id", "call_id", "operator_id",
                                         "diagnostic_artifact", "settlement"}
                        if (set(result) != expected_keys or result["task_id"] != session.task_id
                                or result["call_id"] != source["request"]["call_id"]
                                or not isinstance(result["operator_id"], str) or not result["operator_id"].strip()
                                or event.model_action_receipt_artifact != result["diagnostic_artifact"]):
                            raise ValueError("Invalid rejection resolution identity")
                        self._validate_schema_rejection(session.task_id, source["request"], result["diagnostic_artifact"])
                        actual = budget.settle_rejected_request(reservation_sha256=budget.pending.sha256,
                            receipt_sha256=result["diagnostic_artifact"]["sha256"])
                        if _plain(asdict(actual)) != result["settlement"]:
                            raise ValueError("Invalid conservative rejection accounting")
                        model_rows[-1]["settlement"] = result["settlement"]
                        model_rows[-1]["receipt_artifact"] = result["diagnostic_artifact"]
                        pending = None
                        continue
                    if (set(result) != {"schema_version", "task_id", "call_id", "settlement"}
                            or result["schema_version"] != "1.0.0"
                            or result["task_id"] != session.task_id
                            or result["call_id"] != source["request"]["call_id"]):
                        raise ValueError("Invalid provider settlement identity")
                    actual = settle_provider_call(budget, self._providers, call_id=result["call_id"])
                    bundle = self._providers.load(task_id=session.task_id, call_id=result["call_id"])
                    if (_plain(asdict(actual)) != result["settlement"]
                            or event.model_action_receipt_artifact != bundle.receipt_artifact):
                        raise ValueError("Settlement differs from provider evidence")
                    model_rows[-1]["settlement"] = result["settlement"]
                    model_rows[-1]["receipt_artifact"] = event.model_action_receipt_artifact
                pending = None
            else:
                raise ValueError("Unexpected budget event kind")
        return budget

    def confirm_task_boundary(self, task_id, packet, *, expected_sha256, researcher_id, symbols):
        """Researcher-facing attestation; never called autonomously by the loop."""
        replay = prepare_confirmation_packet(
            packet["front_door"], envelope_from_packet(packet), symbols=symbols,
            schema_version=packet["schema_version"], runs_root=self._runs_root,
        )
        if replay != packet or packet["task_id"] != task_id:
            raise ValueError("Boundary packet replay/identity mismatch")
        confirmation = confirm_packet(packet, expected_sha256=expected_sha256,
                                      researcher_id=researcher_id, runs_root=self._runs_root)
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            prior = [e for e in state.events if e.action_type is _BOUNDARY
                     and e.event_kind is ControlEventKind.ACTION_BINDING]
            if prior:
                payload = self._verify_child_artifact(prior[0].child_artifact, task_id=task_id)
                if payload["confirmation"] != confirmation:
                    raise ValueError("Task already has a different boundary confirmation")
                return confirmation
            ref = self._persist(task_id, "task_boundary_confirmation", {
                "schema_version": "1.0.0", "task_id": task_id, "confirmation": confirmation,
            })
            if state.pending_action_intent is None:
                self._append(state, _BOUNDARY, ref)
                state = self._load_state_unlocked(task_id)
            elif (state.pending_action_intent.action_type is not _BOUNDARY
                  or state.pending_action_intent.model_action_request_artifact != ref):
                raise ValueError("A different control operation is pending")
            self._append(state, _BOUNDARY, ref, result_ref=ref)
            return confirmation

    def confirmed_boundary(self, task_id):
        with self.read_state(task_id) as state:
            for event in state.events:
                if event.action_type is _BOUNDARY and event.event_kind is ControlEventKind.ACTION_BINDING:
                    return self._verify_child_artifact(event.child_artifact, task_id=task_id)["confirmation"]
            raise ValueError("No researcher-confirmed task boundary")

    def _persist(self, task_id, kind, payload):
        root = self._runs_root / task_id / "model_budget_artifacts"
        ensure_private_directory_chain(
            self._runs_root, root, create=True, error_type=ValueError,
            invalid_directory_message="Unsafe budget Artifact directory",
        )
        content = _bytes(payload)
        reject_sensitive_json_fields(
            content, error_type=ValueError, invalid_json_message="Invalid budget JSON",
            sensitive_field_message="Credential field in budget Artifact", nesting_message="Nested budget JSON",
        )
        path = root / f"{kind}_{hashlib.sha256(content).hexdigest()}.json"
        reference = artifact_reference(artifact_type=kind,
                                       relative_path=path.relative_to(self._runs_root).as_posix(), content=content)
        try:
            write_private(path, content)
            fsync_directory(root)
        except FileExistsError:
            self._verify_child_artifact(reference, task_id=task_id)
        return reference

    def bind_literature_admission(self, task_id, *, evidence_manifest_id, citation_verification_id):
        """Deterministically bind sources; not another researcher decision."""
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            budget = self._project(state.events, state.session)
            confirmations = [self._verify_child_artifact(e.child_artifact, task_id=task_id)["confirmation"]
                             for e in state.events if e.action_type is _BOUNDARY
                             and e.event_kind is ControlEventKind.ACTION_BINDING]
            if len(confirmations) != 1:
                raise ValueError("Literature admission requires a confirmed boundary")
            admission = derive_admission(
                root=self._runs_root, task_id=task_id, confirmation=confirmations[0], budget=budget,
                network_rows=self._network_rows(state), evidence_manifest_id=evidence_manifest_id,
                citation_verification_id=citation_verification_id,
            )
            payload = {"schema_version": "1.0.0", "task_id": task_id,
                       "evidence_manifest_id": evidence_manifest_id,
                       "citation_verification_id": citation_verification_id, "admission": admission}
            for event in state.events:
                if event.action_type is _ADMISSION and event.event_kind is ControlEventKind.ACTION_BINDING:
                    prior = self._verify_child_artifact(event.child_artifact, task_id=task_id)
                    if prior["evidence_manifest_id"] == evidence_manifest_id:
                        if _bytes(prior) != _bytes(payload):
                            raise ValueError("Search already has a different admission")
                        return event.child_artifact
            ref = self._persist(task_id, "task_literature_admission", payload)
            if state.pending_action_intent is None:
                self._append(state, _ADMISSION, ref)
                state = self._load_state_unlocked(task_id)
            elif (state.pending_action_intent.action_type is not _ADMISSION
                  or state.pending_action_intent.model_action_request_artifact != ref):
                raise ValueError("A different control operation is pending")
            self._append(state, _ADMISSION, ref, result_ref=ref)
            return ref

    def literature_admission(self, task_id, reference):
        """Deep replay validates the source-derived proof, not just its hash."""
        with self.read_state(task_id) as state:
            bound = [e for e in state.events if e.action_type is _ADMISSION
                     and e.event_kind is ControlEventKind.ACTION_BINDING and e.child_artifact == reference]
            if len(bound) != 1:
                raise ValueError("Literature admission is not bound in this task journal")
            return self._verify_child_artifact(reference, task_id=task_id)

    def bind_literature_outcome(self, task_id, *, plan_artifact, flow_result,
                                predecessor_outcome_sha256=None, successor_authorization_sha256=None):
        """Bind derived stage results; no researcher approval or report permission."""
        from pca_research_agent.coordinator.task_outcome_binding import (
            derive_bound_outcome,
            terminal_selectors,
        )

        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            budget = self._project(state.events, state.session)
            confirmations = [e for e in state.events if e.action_type is _BOUNDARY
                             and e.event_kind is ControlEventKind.ACTION_BINDING]
            if len(confirmations) != 1:
                raise ValueError("Task outcome requires a confirmed boundary")
            confirmation_ref = confirmations[0].child_artifact
            confirmation = self._verify_child_artifact(confirmation_ref, task_id=task_id)["confirmation"]
            admission_ref = flow_result["task_literature_admission_artifact"]
            admitted = [e for e in state.events if e.action_type is _ADMISSION
                        and e.event_kind is ControlEventKind.ACTION_BINDING and e.child_artifact == admission_ref]
            if len(admitted) != 1:
                raise ValueError("Task outcome requires a journal-bound admission")
            selectors = terminal_selectors(flow_result)
            outcome = derive_bound_outcome(
                self, task_id=task_id, plan_ref=plan_artifact, admission_ref=admission_ref,
                bound=self._verify_child_artifact(admission_ref, task_id=task_id), selectors=selectors,
                confirmation=confirmation, confirmation_ref=confirmation_ref, budget=budget,
                model_rows=self._model_rows(state),
            )
            payload = {"schema_version": "1.0.0", "task_id": task_id, "plan_artifact": plan_artifact,
                       "admission_artifact": admission_ref, "terminals": selectors, "outcome": outcome}
            if predecessor_outcome_sha256 is not None or successor_authorization_sha256 is not None:
                payload.update(schema_version="1.1.0", predecessor_outcome_sha256=predecessor_outcome_sha256,
                               successor_authorization_sha256=successor_authorization_sha256)
            for event in state.events:
                if event.action_type is _OUTCOME and event.event_kind is ControlEventKind.ACTION_BINDING:
                    prior = self._verify_child_artifact(event.child_artifact, task_id=task_id)
                    if (prior["outcome"]["plan_id"], prior["outcome"]["question_node_id"]) == (
                        outcome["plan_id"], outcome["question_node_id"],
                    ):
                        if _bytes(prior) == _bytes(payload):
                            return event.child_artifact
                        if payload["schema_version"] == "1.0.0":
                            raise ValueError("Question already has a different outcome")
            ref = self._persist(task_id, "task_literature_outcome", payload)
            if state.pending_action_intent is None:
                self._append(state, _OUTCOME, ref)
                state = self._load_state_unlocked(task_id)
            elif (state.pending_action_intent.action_type is not _OUTCOME
                  or state.pending_action_intent.model_action_request_artifact != ref):
                raise ValueError("A different control operation is pending")
            self._append(state, _OUTCOME, ref, result_ref=ref)
            return ref

    def literature_outcomes(self, task_id, *, plan_id):
        """Read rederived, journal-bound outcomes, never caller-authored status."""
        with self.read_state(task_id) as state:
            results = []
            for event in state.events:
                if event.action_type is _OUTCOME and event.event_kind is ControlEventKind.ACTION_BINDING:
                    payload = self._verify_child_artifact(event.child_artifact, task_id=task_id)
                    if payload["outcome"]["plan_id"] == plan_id:
                        entry = {"outcome": payload["outcome"], "artifact": event.child_artifact,
                                 "event_id": event.event_id}
                        if payload["schema_version"] == "1.1.0":
                            entry["predecessor_outcome_sha256"] = payload["predecessor_outcome_sha256"]
                        results.append(entry)
            return tuple(results)

    def _append(self, state, action, request_ref, *, result_ref=None, receipt_ref=None):
        binding = result_ref is not None
        event = self._new_event(
            state=state, schema_version="12.0.0",
            event_kind=ControlEventKind.ACTION_BINDING if binding else ControlEventKind.ACTION_INTENT,
            session_artifact=None, action_type=action,
            action_key_sha256=_sha({"session": state.session.control_session_id,
                                   "action": action.value, "request": request_ref["sha256"]}),
            payload_sha256=request_ref["sha256"], provider_config_identity_sha256=None,
            child_attempt_label=None, decision_recorded_at_utc=None,
            source_action_intent_event_id=state.pending_action_intent.event_id if binding else None,
            child_result_type=result_ref["artifact_type"] if binding else None,
            child_result_id="budget_" + result_ref["sha256"][:16] if binding else None,
            child_artifact=result_ref, plan_id=None, work_node_id=None, attempt_number=None,
            execution_release_sha256=None, prior_outcome_id=None,
            model_action_request_artifact=request_ref, model_action_receipt_artifact=receipt_ref,
        )
        self._validate_event_sequence((*state.events, event), state.session)
        self._append_event_unlocked(event)

    def authorize_one_model_retry(self, task_id, *, failed_receipt_sha256, researcher_id, approval):
        """Append exact authorization; no replacement boundary or reset of usage."""
        self._assert_task_open(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            request = {"schema_version": "1.0.0", "task_id": task_id, "kind": "ONE_RETRY_AMENDMENT",
                "failed_receipt_sha256": failed_receipt_sha256,
                "researcher_id": researcher_id, "approval": approval}
            ref = self._persist(task_id, "task_retry_amendment", request)
            if state.pending_action_intent is None:
                self._append(state, _BIND, ref)
                state = self._load_state_unlocked(task_id)
            elif (state.pending_action_intent.action_type is not _BIND
                    or state.pending_action_intent.model_action_request_artifact != ref):
                raise ValueError("Another operation is pending")
            self._append(state, _BIND, ref, result_ref=ref)
            return ref

    def search_successors(self, task_id):
        """Return verified continuation bindings from the existing control journal."""
        with self.read_state(task_id) as state:
            bindings = []
            for event in state.events:
                if event.action_type is _BIND and event.event_kind is ControlEventKind.ACTION_BINDING:
                    request = self._verify_child_artifact(event.child_artifact, task_id=task_id)
                    if request.get("kind") == "SEARCH_SUCCESSOR":
                        bindings.append({"request": request, "artifact": event.child_artifact})
            return tuple(bindings)

    def authorize_search_successor(self, task_id, *, source_receipt_sha256, parameters,
                                   researcher_id, approval):
        """Persist one explicit continuation without changing the original envelope."""
        from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore

        with ResearchTaskTerminalDecisionStore(self._runs_root).execution_lock(task_id=task_id):
            self._assert_task_open(task_id)
            with self._lock(task_id, shared=False, create=False):
                state = self._load_state_unlocked(task_id)
                request = {"schema_version": "1.0.0", "task_id": task_id,
                    "kind": "SEARCH_SUCCESSOR", "source_receipt_sha256": source_receipt_sha256,
                    "parameters": parameters, "researcher_id": researcher_id, "approval": approval}
                ref = self._persist(task_id, "task_search_successor", request)
                for event in state.events:
                    if (event.action_type is _BIND and event.event_kind is ControlEventKind.ACTION_BINDING
                            and event.child_artifact == ref):
                        return ref
                if state.pending_action_intent is None:
                    self._append(state, _BIND, ref)
                    state = self._load_state_unlocked(task_id)
                elif (state.pending_action_intent.action_type is not _BIND
                        or state.pending_action_intent.model_action_request_artifact != ref):
                    raise ValueError("Another operation is pending")
                self._append(state, _BIND, ref, result_ref=ref)
                return ref

    def bind_envelope(self, task_id: str, envelope: TaskModelEnvelope) -> None:
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            existing = self._project(state.events, state.session)
            if existing is not None:
                if existing.envelope != envelope:
                    raise ValueError("Task already has a different model envelope")
                return
            ref = self._persist(task_id, "task_model_envelope", {
                "schema_version": "1.0.0", "task_id": task_id, "envelope": asdict(envelope),
            })
            if state.pending_action_intent is None:
                self._append(state, _BIND, ref)
                state = self._load_state_unlocked(task_id)
            elif state.pending_action_intent.model_action_request_artifact != ref:
                raise ValueError("A different envelope binding is pending")
            self._append(state, _BIND, ref, result_ref=ref)

    def reserve_call(self, task_id: str, request: dict[str, Any], *, input_token_ceiling: int,
                     work_unit_id: str = "task"):
        from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore

        with ResearchTaskTerminalDecisionStore(self._runs_root).execution_lock(task_id=task_id):
            return self._reserve_open_call(task_id, request, input_token_ceiling=input_token_ceiling,
                                           work_unit_id=work_unit_id)

    def _reserve_open_call(self, task_id, request, *, input_token_ceiling, work_unit_id):
        self._assert_task_open(task_id)
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            budget = self._project(state.events, state.session)
            if budget is None:
                raise ValueError("No bound task model envelope")
            reservation = reserve_provider_request(
                budget, request, input_token_ceiling=input_token_ceiling, work_unit_id=work_unit_id,
            )
            ref = self._persist(task_id, "task_model_reservation", {
                "schema_version": "1.0.0", "task_id": task_id,
                "request": request, "reservation": asdict(reservation),
            })
            self._append(state, _CALL, ref)
            return reservation

    def _validate_schema_rejection(self, task_id, request, diagnostic_ref):
        from pca_research_agent.providers.codex_subscription import schema_rejection_observation

        if diagnostic_ref.get("artifact_type") != "subscription_transport_diagnostic":
            raise ValueError("Expected native transport diagnostic")
        value = self._verify_child_artifact(diagnostic_ref, task_id=task_id)
        if (set(value) != {"schema_version", "task_id", "call_id", "request_sha256", "outcome", "diagnostic"}
                or value["schema_version"] != "1.0.0" or value["task_id"] != task_id
                or value["call_id"] != request["call_id"] or value["request_sha256"] != _sha(request)
                or value["outcome"] != "UNRESOLVED_NOT_SETTLED"
                or schema_rejection_observation(value["diagnostic"]) is None):
            raise ValueError("Diagnostic does not prove exact request schema rejection")

    def resolve_schema_rejection(self, task_id, call_id, *, diagnostic_ref, operator_id):
        """Explicit append-only recovery; never called automatically by execute()."""
        if not isinstance(operator_id, str) or not operator_id.strip():
            raise ValueError("Explicit recovery operator is required")
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            budget = self._project(state.events, state.session)
            rows = self._model_rows(state)
            if not rows or rows[-1]["request"]["call_id"] != call_id or rows[-1]["settlement"] is not None:
                raise ValueError("Recovery must target the one pending call")
            self._validate_schema_rejection(task_id, rows[-1]["request"], diagnostic_ref)
            settlement = budget.settle_rejected_request(reservation_sha256=budget.pending.sha256,
                                                       receipt_sha256=diagnostic_ref["sha256"])
            ref = self._persist(task_id, "task_model_rejection_resolution", {
                "schema_version": "2.0.0", "kind": "SCHEMA_REJECTION_RESOLUTION",
                "task_id": task_id, "call_id": call_id, "operator_id": operator_id,
                "diagnostic_artifact": diagnostic_ref, "settlement": asdict(settlement)})
            self._append(state, _CALL, state.pending_action_intent.model_action_request_artifact,
                         result_ref=ref, receipt_ref=diagnostic_ref)
            return settlement

    def _invalid_output_usage(self, task_id, request, diagnostic_ref):
        from pca_research_agent.providers.codex_subscription import parse_events

        if diagnostic_ref.get("artifact_type") != "subscription_transport_diagnostic":
            raise ValueError("Expected native transport diagnostic")
        value = self._verify_child_artifact(diagnostic_ref, task_id=task_id)
        if (set(value) != {"schema_version", "task_id", "call_id", "request_sha256", "outcome", "diagnostic"}
                or value["schema_version"] != "1.0.0" or value["task_id"] != task_id
                or value["call_id"] != request["call_id"] or value["request_sha256"] != _sha(request)
                or value["outcome"] != "UNRESOLVED_NOT_SETTLED"):
            raise ValueError("Invalid output diagnostic identity mismatch")
        diagnostic = value["diagnostic"]
        raw = bytes.fromhex(diagnostic["stdout_hex"])
        if (diagnostic["reason"] != "ValidationError" or diagnostic["exit_code"] != 0
                or hashlib.sha256(raw).hexdigest() != diagnostic["stdout_sha256"]):
            raise ValueError("Diagnostic does not prove completed invalid output")
        parsed = parse_events(raw, exit_code=0)
        candidate = json.loads(parsed["output_text"])
        errors = list(Draft202012Validator(request["request_body"]["output_schema"],
            format_checker=FormatChecker()).iter_errors(candidate))
        if not errors:
            raise ValueError("Valid output cannot be settled as schema failure")
        return parsed["usage"]

    def resolve_invalid_output(self, task_id, call_id, *, diagnostic_ref, operator_id):
        """Account verified generation as FAILED, never grant another attempt."""
        if not isinstance(operator_id, str) or not operator_id.strip():
            raise ValueError("Explicit recovery operator is required")
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            budget = self._project(state.events, state.session)
            rows = self._model_rows(state)
            if not rows or rows[-1]["request"]["call_id"] != call_id or rows[-1]["settlement"] is not None:
                raise ValueError("Resolution must target the one pending call")
            usage = self._invalid_output_usage(task_id, rows[-1]["request"], diagnostic_ref)
            settlement = budget.settle(reservation_sha256=budget.pending.sha256,
                receipt_sha256=diagnostic_ref["sha256"], input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"], cost_usd=None, outcome="FAILED")
            ref = self._persist(task_id, "task_model_invalid_output_resolution", {
                "schema_version": "2.0.0", "kind": "INVALID_OUTPUT_RESOLUTION",
                "task_id": task_id, "call_id": call_id, "operator_id": operator_id,
                "diagnostic_artifact": diagnostic_ref, "settlement": asdict(settlement)})
            self._append(state, _CALL, state.pending_action_intent.model_action_request_artifact,
                         result_ref=ref, receipt_ref=diagnostic_ref)
            return settlement

    def settle_call(self, task_id: str, call_id: str):
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            budget = self._project(state.events, state.session)
            if budget is None or budget.pending is None:
                raise ValueError("No pending model call")
            settlement = settle_provider_call(budget, self._providers, call_id=call_id)
            bundle = self._providers.load(task_id=task_id, call_id=call_id)
            ref = self._persist(task_id, "task_model_settlement", {
                "schema_version": "1.0.0", "task_id": task_id,
                "call_id": call_id, "settlement": asdict(settlement),
            })
            self._append(state, _CALL, state.pending_action_intent.model_action_request_artifact,
                         result_ref=ref, receipt_ref=bundle.receipt_artifact)
            return settlement

    def budget(self, task_id: str) -> TaskModelBudget:
        with self.read_state(task_id) as state:
            budget = self._project(state.events, state.session)
            if budget is None:
                raise ValueError("No bound task envelope")
            return budget

    def model_calls(self, task_id: str) -> tuple[dict[str, Any], ...]:
        """Return verified native call history, including an unresolved intent.

        This is a projection, not another execution journal. Callers must still
        reserve atomically before I/O; this snapshot grants no transport rights.
        """
        with self.read_state(task_id) as state:
            return self._model_rows(state)

    def _model_rows(self, state):
        rows = []
        for event in state.events:
            if event.action_type is not _CALL:
                continue
            if event.event_kind is ControlEventKind.ACTION_INTENT:
                source = self._verify_child_artifact(event.model_action_request_artifact, task_id=state.session.task_id)
                rows.append({"request": source["request"], "reservation": source["reservation"],
                             "settlement": None, "receipt_artifact": None})
            else:
                result = self._verify_child_artifact(event.child_artifact, task_id=state.session.task_id)
                rows[-1]["settlement"] = result["settlement"]
                rows[-1]["receipt_artifact"] = event.model_action_receipt_artifact
        return tuple(rows)

    def network_calls(self, task_id: str) -> tuple[dict[str, Any], ...]:
        """Verified projection, not a second mutable HTTP journal."""
        with self.read_state(task_id) as state:
            return tuple(self._network_rows(state))

    def _network_rows(self, state):
        rows = []
        for event in state.events:
            if event.action_type is not _NETWORK:
                continue
            if event.event_kind is ControlEventKind.ACTION_INTENT:
                request = self._verify_child_artifact(
                    event.model_action_request_artifact, task_id=state.session.task_id)
                if request.get("kind") == "PUBMED_CASE_REVALIDATION":
                    continue
                rows.append({
                    "request": self._verify_child_artifact(
                        event.model_action_request_artifact, task_id=state.session.task_id,
                    ), "result": None, "receipt_artifact": None, "receipt_sha256": None,
                })
            else:
                rows[-1].update(result=self._verify_child_artifact(event.child_artifact, task_id=state.session.task_id),
                                receipt_artifact=event.child_artifact,
                                receipt_sha256=event.child_artifact["sha256"])
        return rows

    def revalidate_pubmed_case(self, task_id, *, source_receipt_sha256, operator_id):
        """Append deterministic revalidation while retaining original failure events."""
        from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore

        with ResearchTaskTerminalDecisionStore(self._runs_root).execution_lock(task_id=task_id):
            self._assert_task_open(task_id)
            with self._lock(task_id, shared=False, create=False):
                state = self._load_state_unlocked(task_id)
                request = {"schema_version": "1.0.0", "task_id": task_id,
                    "kind": "PUBMED_CASE_REVALIDATION", "source_receipt_sha256": source_receipt_sha256,
                    "operator_id": operator_id}
                pending = state.pending_action_intent
                if pending is not None:
                    if (pending.action_type is not _NETWORK or self._verify_child_artifact(
                            pending.model_action_request_artifact, task_id=task_id) != request):
                        raise ValueError("Another operation is pending")
                    request_ref = pending.model_action_request_artifact
                else:
                    request_ref = self._persist(task_id, "task_query_revalidation_request", request)
                confirmation = next(self._verify_child_artifact(e.child_artifact, task_id=task_id)["confirmation"]
                    for e in state.events if e.action_type is _BOUNDARY
                    and e.event_kind is ControlEventKind.ACTION_BINDING)
                receipt = revalidate_case_response(request, self._network_rows(state),
                    confirmation["packet"]["front_door"]["task_boundary"])
                if pending is None:
                    self._append(state, _NETWORK, request_ref)
                    state = self._load_state_unlocked(task_id)
                ref = self._persist(task_id, "task_network_receipt", receipt)
                self._append(state, _NETWORK, request_ref, result_ref=ref, receipt_ref=ref)
                return ref

    def _assert_task_open(self, task_id):
        from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore

        # The existing current terminal pointer is the only closure authority.
        # Read verification uses historical receipts, never this execution guard.
        terminals = ResearchTaskTerminalDecisionStore(self._runs_root)
        if terminals.load_current(task_id=task_id) is not None:
            raise ValueError("Research task is closed; new execution requires a new task")
        terminals.ensure_terminal_inventory_consistent(task_id=task_id)

    def assert_scientific_can_continue(self, task_id):
        self._assert_task_open(task_id)
        with self.read_state(task_id) as state:
            budget = self._project(state.events, state.session)
            if budget is None:
                raise ValueError("No bound task envelope")
            budget.assert_can_continue()
            assert_network_open(self._network_rows(state), budget.envelope.max_attempts)

    def reserve_network_call(self, task_id, request):
        """Persist exact bounded HTTP intent before any transport side effect."""
        from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore

        with ResearchTaskTerminalDecisionStore(self._runs_root).execution_lock(task_id=task_id):
            return self._reserve_open_network_call(task_id, request)

    def _reserve_open_network_call(self, task_id, request):
        self._assert_task_open(task_id)
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            if state.pending_action_intent is not None:
                raise ValueError("An operation is pending; no parallel network call")
            ref = self._persist(task_id, "task_network_request", request)
            self._append(state, _NETWORK, ref)
            return ref

    def record_network_receipt(self, task_id, receipt):
        """Land immutable response evidence; binding can resume after a crash."""
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            pending = state.pending_action_intent
            if pending is None or pending.action_type is not _NETWORK:
                raise ValueError("No pending network call")
            request = self._verify_child_artifact(pending.model_action_request_artifact, task_id=task_id)
            confirmation = next(self._verify_child_artifact(e.child_artifact, task_id=task_id)["confirmation"]
                                for e in state.events if e.action_type is _BOUNDARY
                                and e.event_kind is ControlEventKind.ACTION_BINDING)
            validate_network_receipt(request, confirmation["packet"]["front_door"]["task_boundary"], receipt,
                                     rows=self._network_rows(state)[:-1])
            existing = self._landed_network_receipt(task_id, request)
            if existing is not None:
                if _bytes(self._verify_child_artifact(existing, task_id=task_id)) != _bytes(receipt):
                    raise ValueError("A different HTTP receipt already landed for this request")
                return existing
            return self._persist(task_id, "task_network_receipt", receipt)

    def _landed_network_receipt(self, task_id, request):
        """Recover immutable children by exact request identity; never repeat I/O."""
        matches = []
        root = self._runs_root / task_id / "model_budget_artifacts"
        for path in root.glob("task_network_receipt_*.json"):
            sha = path.name.removeprefix("task_network_receipt_").removesuffix(".json")
            ref = {"artifact_type": "task_network_receipt",
                   "relative_path": path.relative_to(self._runs_root).as_posix(),
                   "sha256": sha, "media_type": "application/json", "byte_size": path.stat().st_size}
            result = self._verify_child_artifact(ref, task_id=task_id)
            if result.get("request_sha256") == _sha(request):
                matches.append(ref)
        if len(matches) > 1:
            raise ValueError("Ambiguous HTTP receipts for one request")
        return matches[0] if matches else None

    def pending_network_receipt(self, task_id):
        with self.read_state(task_id) as state:
            pending = state.pending_action_intent
            if pending is None or pending.action_type is not _NETWORK:
                return None
            request = self._verify_child_artifact(pending.model_action_request_artifact, task_id=task_id)
            return self._landed_network_receipt(task_id, request)

    def settle_network_call(self, task_id, receipt_ref):
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=False, create=False):
            state = self._load_state_unlocked(task_id)
            pending = state.pending_action_intent
            if pending is None or pending.action_type is not _NETWORK:
                raise ValueError("No pending network call")
            self._append(state, _NETWORK, pending.model_action_request_artifact,
                         result_ref=receipt_ref, receipt_ref=receipt_ref)
