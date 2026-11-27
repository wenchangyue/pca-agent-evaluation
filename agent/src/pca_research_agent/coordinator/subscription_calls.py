"""Serial subscription calls using the SAME native task control journal."""
import hashlib
from datetime import UTC, datetime, timedelta

from pca_research_agent.coordinator.scientific_calls import BudgetedScientificCaller, _bytes
from pca_research_agent.providers.codex_subscription import (
    SEMANTICS,
    TRANSPORT,
    SubscriptionTransportError,
    subscription_wire_schema,
    validate_subscription_wire_schema,
)
from pca_research_agent.providers.openai_responses import _read_private_json
from pca_research_agent.providers.scientific_contracts import scientific_provider_input
from pca_research_agent.providers.subscription_receipts import (
    SubscriptionCallStore,
    subscription_contract,
)
from pca_research_agent.review.prompts import (
    AUTHORIZED_REVIEW_VERSION,
    SCOPED_REVIEW_VERSION,
    confirmed_review_context,
    scientific_review_provider_input_payload,
    scientific_review_request_payload,
)
from pca_research_agent.runtime.store_primitives import ensure_private_directory_chain


class SubscriptionScientificCaller(BudgetedScientificCaller):
    """Unknown exits remain pending, and never trigger an automatic second call."""

    def _persist_returned(self, native, outcome, completed):
        # This is evidence capture, NOT a successful receipt or settlement.
        # It precedes even receipt-field extraction, which itself may fail.
        return self.control._persist(self.task_id, "subscription_returned_" + native["call_id"], {
            "schema_version": "1.0.0", "task_id": self.task_id,
            "call_id": native["call_id"], "request_sha256": hashlib.sha256(_bytes(native)).hexdigest(),
            "request": native, "outcome": outcome, "completed_at_utc": completed,
            "status": "CAPTURED_NOT_SETTLED",
        })

    def _persist_receipt(self, native, outcome, completed):
        started = datetime.fromisoformat(native["started_at_utc"])
        ended = datetime.fromisoformat(completed)
        if ended.tzinfo is None or ended < started:
            raise ValueError("Invalid subscription completion timestamp")
        store = SubscriptionCallStore(self.root)
        store.persist(task_id=self.task_id, call_id=native["call_id"], request_payload=native,
                      outcome_payload=outcome, receipt_fields={
                          "schema_version": "2.0.0", "call_id": native["call_id"], "task_id": self.task_id,
                          "provider": "OpenAI", "operation": native["operation"], "status": "SUCCESS",
                          "started_at_utc": native["started_at_utc"], "completed_at_utc": completed,
                          "duration_ms": int((ended-started).total_seconds()*1000),
                          "model_requested": native["request_body"]["model"], "model_returned": None,
                          "reasoning_effort": native["request_body"]["reasoning"]["effort"],
                          "prompt_version": native["prompt_version"],
                          "response_id": outcome["observation"]["thread_id"], "request_id": None,
                          "usage": outcome["observation"]["usage"], "error": None})

    def _recover_returned(self, native):
        store = SubscriptionCallStore(self.root)
        # A landed bundle is validated by settle_call; never overwrite it.
        if store._bundle_path(self.task_id, native["call_id"]).exists():
            return
        root = self.root / self.task_id / "model_budget_artifacts"
        ensure_private_directory_chain(self.root, root, create=False, error_type=ValueError,
                                       invalid_directory_message="Unsafe returned-outcome directory")
        prefix = "subscription_returned_" + native["call_id"] + "_"
        paths = list(root.glob(prefix + "*.json"))
        if not paths:
            return  # Historical/unknown outcomes still fail closed in settle_call.
        if len(paths) != 1:
            raise ValueError("Ambiguous returned subscription outcome")
        payload, raw = _read_private_json(paths[0])
        if (raw != _bytes(payload)
                or paths[0].name != prefix + hashlib.sha256(raw).hexdigest() + ".json"
                or set(payload) != {"schema_version", "task_id", "call_id", "request_sha256",
                                    "request", "outcome", "completed_at_utc", "status"}
                or payload["schema_version"] != "1.0.0"
                or payload["status"] != "CAPTURED_NOT_SETTLED"
                or payload["task_id"] != self.task_id or payload["call_id"] != native["call_id"]
                or payload["request_sha256"] != hashlib.sha256(_bytes(native)).hexdigest()
                or _bytes(payload["request"]) != _bytes(native)):
            raise ValueError("Returned subscription evidence binding mismatch")
        self._persist_receipt(native, payload["outcome"], payload["completed_at_utc"])

    def _prepare_request(self, operation, request):
        confirmation = self.control.confirmed_boundary(self.task_id)
        graph_review = operation == "scientific_review"
        if operation == "literature_scope_review":
            from pca_research_agent.coordinator.literature_scope_review import (
                confirmed_literature_review_request,
            )

            projected = confirmed_literature_review_request(confirmation, runs_root=self.root)
            if _bytes(request) != _bytes(projected):
                raise ValueError("Literature review must target the exact confirmed scope")
            unit = projected["target_sha256"]
            graph_review = True  # Raw independent-review receipt, not a scientific proposal.
        elif graph_review:
            if confirmation["packet"]["schema_version"] == "1.7.0":
                raise ValueError("Literature-only boundary cannot request full-graph approval")
            graph = confirmation["packet"]["front_door"]["research_question_graph"]
            context = confirmed_review_context(confirmation["packet"], confirmation=confirmation)
            if _bytes(request) != _bytes(scientific_review_request_payload(
                    graph, confirmed_delivery_context=context)):
                raise ValueError("Graph review must target confirmed graph")
            projected = scientific_review_provider_input_payload(graph, confirmed_delivery_context=context)
            unit = graph["graph_id"]
        else:
            projected = scientific_provider_input(operation, request)
            unit = projected["task_context"]["workflow_id"]
        return confirmation, projected, unit, graph_review

    def execute(self, operation, request, *, proposal_call_id=None):
        confirmation, projected, unit, graph_review = self._prepare_request(operation, request)
        budget = self.control.budget(self.task_id)
        if budget.envelope.cost_control_semantics != SEMANTICS:
            raise ValueError("Subscription requires its own confirmed envelope")
        if self.config.model != budget.envelope.model or operation not in budget.envelope.stages:
            raise ValueError("Subscription stage/model outside envelope")
        self._review_source(operation, projected, proposal_call_id)
        rows = [row for row in self.control.model_calls(self.task_id)
                if row["reservation"]["stage"] == operation and row["reservation"]["work_unit_id"] == unit]
        for row in rows:
            body = row["request"]["request_body"]
            if (row["request"].get("transport") != TRANSPORT
                    or _bytes(row["request"]["input_payload"]) != _bytes(projected)
                    or body["model"] != self.config.model
                    or body["reasoning"] != {"effort": self.config.reasoning_effort}
                    or body["max_output_tokens"] != self.config.max_output_tokens):
                raise ValueError("Recorded subscription request/config differs")
        if rows and rows[-1]["settlement"] is None:
            self._recover_returned(rows[-1]["request"])
            self.control.settle_call(self.task_id, rows[-1]["request"]["call_id"])
            rows = [row for row in self.control.model_calls(self.task_id)
                    if row["reservation"]["stage"] == operation and row["reservation"]["work_unit_id"] == unit]
        self.control.budget(self.task_id).assert_can_continue()
        original = _bytes(request)
        self.authorize_request(confirmation, operation, request)
        if _bytes(request) != original:
            raise ValueError("Scope guard changed request")
        if rows and rows[-1]["settlement"]["outcome"] == "SUCCESS":
            return self._result(rows[-1]["request"]["call_id"], proposal_call_id, reused=True, graph_review=graph_review)
        all_rows = self.control.model_calls(self.task_id)
        if len(all_rows) >= self.config.max_task_calls:
            raise ValueError("Subscription task turn limit reached")
        started = datetime.now(UTC)
        first = datetime.fromisoformat(all_rows[0]["request"]["started_at_utc"]) if all_rows else started
        if self.config.resume_started_at_utc is not None:
            resumed = datetime.fromisoformat(self.config.resume_started_at_utc)
            if (not any(row["settlement"] and row["settlement"]["outcome"] == "REQUEST_REJECTED"
                        for row in all_rows) or not first <= resumed <= started):
                raise ValueError("Recovery time window requires a resolved request rejection")
            first = resumed
        deadline = first + timedelta(seconds=self.config.max_task_seconds)
        if started >= deadline:
            raise ValueError("Subscription task elapsed-time limit reached")
        call_id = "provider_call_subscription_" + hashlib.sha256(_bytes({
            "task": self.task_id, "operation": operation, "unit": unit,
            "attempt": len(rows) + 1, "input": projected, "envelope": budget.envelope.sha256,
        })).hexdigest()[:32]
        store = SubscriptionCallStore(self.root)
        version = (SCOPED_REVIEW_VERSION if graph_review and "confirmed_delivery_context" in projected else None)
        if version and projected["confirmed_delivery_context"]["schema_version"] == "1.1.0":
            version = AUTHORIZED_REVIEW_VERSION
        schema, prompt, instructions = subscription_contract(operation, store._schema_root, prompt_version=version,
                                                              input_payload=projected)
        # Known local incompatibilities must fail before reserving or invoking a model.
        validate_subscription_wire_schema(subscription_wire_schema(schema))
        native = {"schema_version": "2.0.0", "task_id": self.task_id, "call_id": call_id,
                  "stop_at_utc": deadline.isoformat(),
                  "transport": TRANSPORT, "provider": "OpenAI", "operation": operation,
                  "started_at_utc": started.isoformat(), "prompt_version": prompt,
                  "input_payload": projected,
                  "request_body": {"model": self.config.model,
                      "reasoning": {"effort": self.config.reasoning_effort},
                      "max_output_tokens": self.config.max_output_tokens,
                      "instructions": instructions, "output_schema": schema}}
        original_native = _bytes(native)
        ceiling = self.input_token_bound(native)
        if _bytes(native) != original_native:
            raise ValueError("Input bound changed subscription request")
        self.control.reserve_call(self.task_id, native, input_token_ceiling=ceiling, work_unit_id=unit)
        # A thrown/unknown transport outcome deliberately leaves the reservation
        # pending. Restart can only settle a landed exact receipt, never guess.
        try:
            outcome = self.client.execute(native)
        except SubscriptionTransportError as error:
            self.control._persist(self.task_id, "subscription_transport_diagnostic", {
                "schema_version": "1.0.0", "task_id": self.task_id, "call_id": call_id,
                "request_sha256": hashlib.sha256(_bytes(native)).hexdigest(),
                "outcome": "UNRESOLVED_NOT_SETTLED", "diagnostic": error.diagnostic,
            })
            raise
        ended = datetime.now(UTC)
        outcome = {**outcome, "schema_version": "2.0.0", "call_id": call_id}
        self._persist_returned(native, outcome, ended.isoformat())
        self._persist_receipt(native, outcome, ended.isoformat())
        settlement = self.control.settle_call(self.task_id, call_id)
        if settlement.breaches:
            raise ValueError("Subscription usage exceeded confirmed soft-stop limits")
        return self._result(call_id, proposal_call_id, reused=False, graph_review=graph_review)
