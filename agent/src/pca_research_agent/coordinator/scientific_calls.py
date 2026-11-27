"""Recoverable scientific calls over the native task budget/provider journals.

The task executor supplies a source-and-boundary authorization validator and a
trusted input-token bound. Neither a callback's existence nor this adapter is a
claim that live readiness, graph review or report admission has been achieved.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.providers.openai_responses import (
    OpenAIProviderCallError,
    OpenAIProviderConfig,
    OpenAIScientificReviewClient,
    OpenAIScientificWorkflowClient,
    ProviderCallStore,
)
from pca_research_agent.providers.scientific_contracts import (
    REVIEW_PROPOSALS,
    scientific_provider_input,
)
from pca_research_agent.providers.scientific_receipts import (
    ScientificProviderOutput,
    materialize_scientific_output,
)
from pca_research_agent.providers.subscription_receipts import source_model, source_output
from pca_research_agent.review.prompts import (
    scientific_review_provider_input_payload,
    scientific_review_request_payload,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def _bytes(value):
    return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid call input")


@dataclass(frozen=True)
class ScientificCallResult:
    call_id: str
    output: ScientificProviderOutput
    reused: bool


class BudgetedScientificCaller:
    """Serial calls/recovery; no per-call human approval or second state file.

    authorize_request must reconstruct the native request from verified source
    artifacts, bind it to the confirmed graph/scope and require scientific review.
    input_token_bound must bound the actual full provider request, not just the
    abstract text. Production wiring must provide these checks, not no-op hooks.
    """

    def __init__(
        self, *, runs_root: Path, task_id: str, config: OpenAIProviderConfig,
        client, authorize_request: Callable[[dict, str, dict], None],
        input_token_bound: Callable[[dict], int],
    ):
        if config.max_retries != 0:
            raise ValueError("Task model configuration requires max_retries=0")
        self.root = runs_root
        self.task_id = task_id
        self.config = config
        self.client = client
        self.control = TaskBudgetControlStore(runs_root)
        self.providers = ProviderCallStore(runs_root)
        self.authorize_request = authorize_request
        self.input_token_bound = input_token_bound

    def execute(self, operation: str, request: dict, *, proposal_call_id: str | None = None):
        confirmation = self.control.confirmed_boundary(self.task_id)
        if confirmation["packet"]["schema_version"] in {"1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}:
            raise ValueError("Scoped boundaries currently require the subscription transport")
        graph_review = operation == "scientific_review"
        if graph_review:
            graph = confirmation["packet"]["front_door"]["research_question_graph"]
            if _bytes(request) != _bytes(scientific_review_request_payload(graph)):
                raise ValueError("Graph review must target the exact confirmed question graph")
        original = _bytes(request)
        projected = (scientific_review_provider_input_payload(graph) if graph_review
                     else scientific_provider_input(operation, request))
        unit = graph["graph_id"] if graph_review else projected["task_context"]["workflow_id"]
        self._review_source(operation, projected, proposal_call_id)
        while True:
            budget = self.control.budget(self.task_id)
            if (self.config.model != budget.envelope.model
                    or operation not in budget.envelope.stages):
                raise ValueError("Scientific call is outside the confirmed model envelope")
            if any(row.breaches for row in budget.settlements):
                raise ValueError("A prior boundary breach blocks scientific execution")
            history = [row for row in self.control.model_calls(self.task_id)
                       if row["reservation"]["stage"] == operation
                       and row["reservation"]["work_unit_id"] == unit]
            for row in history:
                recorded = row["request"]
                body = recorded["request_body"]
                if (_bytes(recorded["input_payload"]) != _bytes(projected)
                        or body["model"] != self.config.model
                        or body["reasoning"] != {"effort": self.config.reasoning_effort}
                        or body["max_output_tokens"] != self.config.max_output_tokens):
                    raise ValueError("Scientific unit already records a different request/config")
                if (getattr(self.config, "prompt_cache_mode", None) is not None
                        and body.get("prompt_cache_options") != {"mode": self.config.prompt_cache_mode}):
                    raise ValueError("Scientific unit records a different cache policy")
            if history and history[-1]["settlement"] is None:
                # A receipt may have landed before a crash. If it did not, its
                # uncertain side effect stays pending; never issue a blind retry.
                self.control.settle_call(self.task_id, history[-1]["request"]["call_id"])
                continue
            if budget.pending is not None:
                raise ValueError("Another model call is unresolved")
            # Accounting recovery performs no transport. Settle a landed receipt
            # first, then recheck current sources before either reuse or new I/O.
            # Otherwise a scope guard's pending-call stop would prevent recovery
            # of the very call whose receipt can safely close that pending state.
            if _bytes(request) != original:
                raise ValueError("Native request changed during accounting recovery")
            self.authorize_request(confirmation, operation, request)
            if _bytes(request) != original:
                raise ValueError("Authorization must not rewrite the native request")
            if history and history[-1]["settlement"]["outcome"] == "SUCCESS":
                return self._result(history[-1]["request"]["call_id"], proposal_call_id,
                                    reused=True, graph_review=graph_review)
            identity = {"task": self.task_id, "operation": operation, "unit": unit,
                        "attempt": len(history) + 1, "input": projected,
                        "envelope": budget.envelope.sha256}
            call_id = "provider_call_" + hashlib.sha256(_bytes(identity)).hexdigest()[:32]

            def reserve(native_request):
                original_bytes = _bytes(native_request)
                ceiling = self.input_token_bound(native_request)
                if _bytes(native_request) != original_bytes:
                    raise ValueError("Token bound must not rewrite the provider request")
                self.control.reserve_call(
                    self.task_id, native_request,
                    input_token_ceiling=ceiling, work_unit_id=unit,
                )

            transport_type = OpenAIScientificReviewClient if graph_review else OpenAIScientificWorkflowClient
            transport = transport_type(
                task_id=self.task_id, runs_root=self.root, config=self.config,
                client=self.client, call_id_factory=lambda value=call_id: value, before_call=reserve,
            )
            try:
                if graph_review:
                    transport.review_question_graph(request)
                else:
                    transport.execute_scientific_request(operation, request)
            except OpenAIProviderCallError:
                # Only an exact terminal receipt with complete usage can close
                # an attempt. Missing usage/receipt propagates and stays pending.
                self.control.settle_call(self.task_id, call_id)
                continue
            settled = self.control.settle_call(self.task_id, call_id)
            if settled.breaches:
                raise ValueError("Scientific call exceeded the confirmed boundary")
            return self._result(call_id, proposal_call_id, reused=False, graph_review=graph_review)

    def _result(self, call_id, proposal_call_id, *, reused, graph_review=False):
        if graph_review:
            bundle = self.providers.load(task_id=self.task_id, call_id=call_id)
            candidate = bundle.outcome["parsed_output"]
            if (bundle.receipt.operation not in {"scientific_review", "literature_scope_review"} or bundle.receipt.status != "SUCCESS"
                    or source_model(bundle) != bundle.receipt.model_requested
                    or any(key in bundle.request["request_body"] for key in ("previous_response_id", "conversation"))
                    or _bytes(source_output(bundle)) != _bytes(candidate)):
                raise ValueError("Graph-review receipt does not verify the exact structured output")
            return ScientificCallResult(call_id, ScientificProviderOutput(
                candidate, bundle.receipt_artifact, None,
                ("STATELESS_REVIEW_OF_CONFIRMED_LITERATURE_SCOPE" if bundle.receipt.operation == "literature_scope_review"
                 else "STATELESS_REVIEW_OF_CONFIRMED_GRAPH"),
            ), reused)
        return ScientificCallResult(call_id, materialize_scientific_output(
            self.providers, task_id=self.task_id, call_id=call_id,
            proposal_call_id=proposal_call_id,
        ), reused)

    def _review_source(self, operation, request, proposal_call_id):
        """Reject missing/foreign/unfunded proposal evidence before review I/O."""
        if operation not in REVIEW_PROPOSALS:
            if proposal_call_id is not None:
                raise ValueError("Proposal operation cannot claim reviewer provenance")
            return
        candidates = [row for row in self.control.model_calls(self.task_id)
                      if row["request"]["call_id"] == proposal_call_id]
        if (len(candidates) != 1 or candidates[0]["settlement"] is None
                or candidates[0]["settlement"]["outcome"] != "SUCCESS"
                or candidates[0]["settlement"]["breaches"]
                or candidates[0]["request"]["operation"] != REVIEW_PROPOSALS[operation]):
            raise ValueError("Review requires its settled exact proposal")
        source = candidates[0]["request"]["input_payload"]
        if source["task_context"]["workflow_id"] != request["task_context"]["workflow_id"]:
            raise ValueError("Review proposal belongs to another scientific unit")
        proposal = materialize_scientific_output(
            self.providers, task_id=self.task_id, call_id=proposal_call_id,
        )
        if operation == "pubmed_relevance_blind_review":
            if any(_bytes(request[key]) != _bytes(source[key])
                   for key in ("task_context", "external_data")):
                raise ValueError("Blind review differs from its proposal source")
        else:
            supplied = (request["model_generated_input"]["proposal"]
                        if operation == "explicit_claim_review" else request["validated_proposal"])
            if _bytes(supplied) != _bytes(proposal.payload):
                raise ValueError("Review did not receive the exact recorded proposal")
