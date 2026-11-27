"""Recorded preparation adapter using the existing reservation/receipt journal.

Not a production entry or a boundary confirmation. The caller must supply a
source-bound authorization guard and a separately authorized preparation envelope.
No retrieval, scientific review, claim admission or execution stages are allowed.
"""
import hashlib

from pca_research_agent.coordinator.scientific_calls import ScientificCallResult, _bytes
from pca_research_agent.coordinator.subscription_calls import SubscriptionScientificCaller
from pca_research_agent.providers.scientific_receipts import ScientificProviderOutput
from pca_research_agent.providers.subscription_receipts import source_model, source_output

PREPARATION_OPERATIONS = frozenset({"research_intent_extraction", "question_graph_composition"})
ACTION_PREPARATION_OPERATIONS = PREPARATION_OPERATIONS | {"requested_action_classification"}


class SubscriptionPreparationCaller(SubscriptionScientificCaller):
    """Reuse serial accounting and crash recovery, without a second state owner."""

    def _prepare_request(self, operation, request):
        if operation not in ACTION_PREPARATION_OPERATIONS:
            raise ValueError("Preparation cannot execute scientific or retrieval stages")
        budget = self.control.budget(self.task_id)
        if not set(budget.envelope.stages).issubset(ACTION_PREPARATION_OPERATIONS):
            raise ValueError("Preparation requires a preparation-only envelope")
        # Stable unit per stage: changed input needs a new authorized task, not
        # an untracked call under a new hash-derived work unit.
        context = {"mode": "PREPARATION_NOT_BOUNDARY_CONFIRMATION",
                   "task_id": self.task_id, "envelope_sha256": budget.envelope.sha256}
        return context, request, operation, False

    def _result(self, call_id, proposal_call_id, *, reused, graph_review=False):
        if proposal_call_id is not None or graph_review:
            raise ValueError("Preparation cannot claim reviewer provenance")
        bundle = self.providers.load(task_id=self.task_id, call_id=call_id)
        candidate = source_output(bundle)
        if (bundle.receipt.operation not in ACTION_PREPARATION_OPERATIONS
                or bundle.receipt.status != "SUCCESS"
                or source_model(bundle) != self.config.model
                or _bytes(candidate) != _bytes(bundle.outcome["parsed_output"])):
            raise ValueError("Preparation receipt does not verify its output")
        return ScientificCallResult(call_id, ScientificProviderOutput(
            candidate, bundle.receipt_artifact, None, "SEMANTIC_CANDIDATE_NOT_SCIENTIFIC_APPROVAL",
        ), reused)


class RecordedPreparationClient:
    """Expose native decomposition contracts while retaining verified call IDs."""

    def __init__(self, caller):
        self.caller = caller
        self.bindings = {}

    def _call(self, operation, request):
        result = self.caller.execute(operation, request)
        self.bindings[operation] = {"call_id": result.call_id,
                                    "request_sha256": hashlib.sha256(_bytes(request)).hexdigest(),
                                    "receipt": result.output.receipt_artifact}
        return result.output.payload

    def extract_research_intent(self, request):
        return self._call("research_intent_extraction", request)

    def compose_question_graph(self, request):
        return self._call("question_graph_composition", request)

    def classify_dispatch(self, request):
        return self._call("requested_action_classification", request)


def replay_recorded_preparation(*, runs_root, task_id, symbols, answer_rounds=None,
                                preparation_profile=None, action_aware=False):
    """Rebuild from settled receipts, not a caller's asserted STRUCTURED_MODEL label.

    Read-only: returns source-bound candidate evidence, not an execution packet.
    No second model call is possible on this path.
    """
    from pca_research_agent.coordinator.store import _normalize_text
    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
    from pca_research_agent.decomposition.strict_preparation import prepare_strict_research
    from pca_research_agent.providers.codex_subscription import SEMANTICS
    from pca_research_agent.providers.subscription_receipts import SubscriptionCallStore

    control = TaskBudgetControlStore(runs_root)
    budget = control.budget(task_id)
    rows = control.model_calls(task_id)
    order = (["requested_action_classification"] if action_aware else []) + [
        "research_intent_extraction", "question_graph_composition"]
    if (budget.envelope.cost_control_semantics != SEMANTICS or budget.pending is not None
            or set(budget.envelope.stages) != set(order)
            or [row["request"]["operation"] for row in rows]
            != order
            or any(row["settlement"] is None or row["settlement"]["outcome"] != "SUCCESS"
                   or row["settlement"]["breaches"] for row in rows)):
        raise ValueError("Preparation requires two settled, unbreached native calls")
    bundles = {row["request"]["operation"]: SubscriptionCallStore(runs_root).load(
        task_id=task_id, call_id=row["request"]["call_id"]) for row in rows}
    raw = bundles["research_intent_extraction"].request["input_payload"]["raw_text"]
    with control.read_state(task_id) as state:
        if _normalize_text(raw) != state.session.normalized_request:
            raise ValueError("Preparation differs from its native session question")

    class ReplayClient:
        def classify_dispatch(self, request):
            return self._replay("requested_action_classification", request)

        def _replay(self, operation, request):
            bundle = bundles[operation]
            if _bytes(request) != _bytes(bundle.request["input_payload"]):
                raise ValueError("Preparation request does not replay from recorded sources")
            return source_output(bundle)

        def extract_research_intent(self, request):
            return self._replay("research_intent_extraction", request)

        def compose_question_graph(self, request):
            return self._replay("question_graph_composition", request)

    client = ReplayClient()
    candidate = prepare_strict_research(raw, intent_client=client, graph_client=client,
                                       symbols=symbols, answer_rounds=answer_rounds,
                                       preparation_profile=preparation_profile,
                                       action_client=client if action_aware else None)
    if candidate["status"] != "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING":
        raise ValueError("Recorded preparation did not produce a valid candidate")
    return {"binding_version": "strict_semantic_binding_v1", "preparation_task_id": task_id,
            "envelope_sha256": budget.envelope.sha256, "candidate": candidate,
            "receipts": {op: bundle.receipt_artifact for op, bundle in bundles.items()},
            "execution_authorized": False, "scientific_review_required": True}
