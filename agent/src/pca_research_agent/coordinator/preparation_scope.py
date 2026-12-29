"""Source-bound authorization for semantic preparation, not research execution.

The scope is pinned by the existing native model envelope. Each request is
reconstructed from that scope and settled evidence, rather than trusted because
an authorization callback exists. No model or network I/O happens here.
"""
import hashlib
import json

from pca_research_agent.coordinator.scientific_calls import _bytes
from pca_research_agent.coordinator.store import _normalize_text
from pca_research_agent.coordinator.subscription_preparation import (
    ACTION_PREPARATION_OPERATIONS,
    PREPARATION_OPERATIONS,
)
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.decomposition.playbooks import locate_default_registry
from pca_research_agent.decomposition.preparation_profiles import validate_preparation_profile
from pca_research_agent.decomposition.strict_composition import (
    STRICT_COMPOSITION_VERSION,
    STRICT_INTENT_VERSION,
)
from pca_research_agent.decomposition.strict_preparation import prepare_strict_research
from pca_research_agent.providers.codex_subscription import SEMANTICS
from pca_research_agent.providers.subscription_receipts import SubscriptionCallStore, source_output


def _registry_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.json"))}


def preparation_scope(raw_text, *, symbols, answer_rounds=None, registry_path=None,
                      preparation_profile=None, action_aware=False):
    """Build an inert scope; its hash must be bound by the authorized entry."""
    validate_preparation_profile(preparation_profile)
    if not isinstance(action_aware, bool):
        raise TypeError("action_aware must be a boolean")
    rounds = [] if answer_rounds is None else answer_rounds
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Preparation requires a research question")
    if not isinstance(rounds, list) or any(not isinstance(row, dict) for row in rounds):
        raise ValueError("Clarifications must be an ordered list of objects")
    return json.loads(_bytes({
        "schema_version": "1.3.0" if action_aware else "1.2.0" if preparation_profile else "1.1.0",
        **({"action_aware": True, "action_prompt_version": "requested_action.v1"} if action_aware else {}),
        "mode": "SEMANTIC_PREPARATION_ONLY",
        **({"preparation_profile": preparation_profile} if preparation_profile else {}),
        "intent_prompt_version": STRICT_INTENT_VERSION,
        "composition_prompt_version": STRICT_COMPOSITION_VERSION,
        "raw_text": raw_text, "answer_rounds": rounds,
        "hgnc_snapshot_sha256": symbols.sha256,
        "registry_files_sha256": _registry_hashes(registry_path or locate_default_registry()),
        "operations": sorted(ACTION_PREPARATION_OPERATIONS if action_aware else PREPARATION_OPERATIONS),
        "research_execution_authorized": False,
    }))


def preparation_scope_sha256(scope):
    return hashlib.sha256(_bytes(scope)).hexdigest()


class SourceBoundRequestedAction:
    """One explicitly enveloped classification; cannot reuse legacy stage authority."""

    def __init__(self, *, runs_root, task_id, raw_text):
        from pca_research_agent.dispatcher.gates import normalize_input
        from pca_research_agent.dispatcher.models import DispatchRequest
        from pca_research_agent.dispatcher.requested_action import action_dispatch_request

        self.task_id = task_id
        self.control = TaskBudgetControlStore(runs_root)
        self._request_bytes = _bytes(action_dispatch_request(
            DispatchRequest(raw_text=raw_text), normalize_input(raw_text)))
        self.request_sha256 = hashlib.sha256(self._request_bytes).hexdigest()

    @property
    def request(self):
        return json.loads(self._request_bytes)

    def __call__(self, context, operation, request):
        budget = self.control.budget(self.task_id)
        if (operation != "requested_action_classification"
                or budget.envelope.stages != ("requested_action_classification",)
                or budget.envelope.boundary_sha256 != self.request_sha256
                or budget.envelope.cost_control_semantics != SEMANTICS
                or context != {"mode": "PREPARATION_NOT_BOUNDARY_CONFIRMATION",
                               "task_id": self.task_id, "envelope_sha256": budget.envelope.sha256}
                or _bytes(request) != _bytes(self.request)):
            raise ValueError("Requested-action classification differs from its exact envelope")
        with self.control.read_state(self.task_id) as state:
            if state.session.normalized_request != _normalize_text(self.request["raw_text"]):
                raise ValueError("Requested-action input differs from native session")


class SourceBoundPreparationScope:
    def __init__(self, *, runs_root, task_id, scope, symbols, registry_path=None):
        self.root, self.task_id = runs_root, task_id
        # Keep immutable serialized bytes, not the caller's mutable dictionary.
        self._scope_bytes = _bytes(scope)
        self.symbols = symbols
        self.registry_path = registry_path or locate_default_registry()
        self.control = TaskBudgetControlStore(runs_root)

    def __call__(self, context, operation, request):
        scope = json.loads(self._scope_bytes)
        expected_scope = preparation_scope(scope["raw_text"], symbols=self.symbols,
            answer_rounds=scope["answer_rounds"], registry_path=self.registry_path,
            preparation_profile=scope.get("preparation_profile"), action_aware=scope.get("action_aware", False))
        if _bytes(expected_scope) != self._scope_bytes:
            raise ValueError("Preparation source scope changed or contains unsupported fields")
        budget = self.control.budget(self.task_id)
        operations = ACTION_PREPARATION_OPERATIONS if scope.get("action_aware") else PREPARATION_OPERATIONS
        if (operation not in operations
                or set(budget.envelope.stages) != operations
                or budget.envelope.cost_control_semantics != SEMANTICS
                or budget.envelope.boundary_sha256 != preparation_scope_sha256(scope)
                or context != {"mode": "PREPARATION_NOT_BOUNDARY_CONFIRMATION",
                               "task_id": self.task_id, "envelope_sha256": budget.envelope.sha256}):
            raise ValueError("Preparation is outside its pinned native envelope")
        with self.control.read_state(self.task_id) as state:
            if state.session.normalized_request != _normalize_text(scope["raw_text"]):
                raise ValueError("Preparation scope differs from its native session")
        rows = self.control.model_calls(self.task_id)
        if any(row["settlement"] is None or row["settlement"]["outcome"] != "SUCCESS"
               or row["settlement"]["breaches"] for row in rows):
            raise ValueError("Preparation has unresolved or failed prior evidence")

        class RequestCaptured(Exception):
            pass

        expected = []
        bundles = SubscriptionCallStore(self.root)

        class Reconstruct:
            def classify_dispatch(inner, native_request):
                if operation == "requested_action_classification":
                    expected.append(native_request)
                    raise RequestCaptured
                if not rows or rows[0]["request"]["operation"] != "requested_action_classification":
                    raise ValueError("Intent requires its first settled action call")
                bundle = bundles.load(task_id=self.task_id, call_id=rows[0]["request"]["call_id"])
                if _bytes(bundle.request["input_payload"]) != _bytes(native_request):
                    raise ValueError("Recorded action request differs from preparation scope")
                return source_output(bundle)

            def extract_research_intent(inner, native_request):
                if operation == "research_intent_extraction":
                    expected.append(native_request)
                    raise RequestCaptured
                matches = [row for row in rows
                           if row["request"]["operation"] == "research_intent_extraction"]
                index = 1 if scope.get("action_aware") else 0
                if len(matches) != 1 or rows[index] != matches[0]:
                    raise ValueError("Composition requires its first settled intent call")
                bundle = bundles.load(task_id=self.task_id, call_id=matches[0]["request"]["call_id"])
                if _bytes(bundle.request["input_payload"]) != _bytes(native_request):
                    raise ValueError("Recorded intent request differs from preparation scope")
                return source_output(bundle)

            def compose_question_graph(inner, native_request):
                expected.append(native_request)
                raise RequestCaptured

        client = Reconstruct()
        try:
            prepare_strict_research(scope["raw_text"], intent_client=client, graph_client=client,
                answer_rounds=scope["answer_rounds"], symbols=self.symbols,
                registry_path=self.registry_path,
                preparation_profile=scope.get("preparation_profile"),
                action_client=client if scope.get("action_aware") else None)
        except RequestCaptured:
            pass
        if len(expected) != 1 or _bytes(expected[0]) != _bytes(request):
            raise ValueError("Preparation request does not match its source reconstruction")
