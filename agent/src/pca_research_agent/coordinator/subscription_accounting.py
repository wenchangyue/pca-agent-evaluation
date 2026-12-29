"""Subscription native reservation/settlement, never an API invoice."""
import hashlib

from pca_research_agent.providers.codex_subscription import SEMANTICS, TRANSPORT
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def reserve_subscription(budget, request, *, input_token_ceiling, work_unit_id):
    body = request.get("request_body", {})
    if (budget.envelope.cost_control_semantics != SEMANTICS
            or request.get("schema_version") != "2.0.0"
            or request.get("transport") != TRANSPORT
            or request.get("task_id") != budget.envelope.task_id
            or request.get("provider") != "OpenAI"
            or body.get("model") != budget.envelope.model
            or set(body) != {"model", "reasoning", "max_output_tokens", "output_schema", "instructions"}):
        raise ValueError("Subscription request outside confirmed envelope")
    raw = canonical_json_bytes(dict(request), error_type=ValueError, error_message="Invalid subscription request")
    return budget.reserve(stage=request["operation"], request_sha256=hashlib.sha256(raw).hexdigest(),
                          input_token_ceiling=input_token_ceiling, max_output_tokens=body["max_output_tokens"],
                          work_unit_id=work_unit_id)


def settle_subscription(budget, bundle):
    pending, receipt = budget.pending, bundle.receipt
    if (budget.envelope.cost_control_semantics != SEMANTICS or pending is None
            or receipt.model_requested != budget.envelope.model or receipt.model_returned is not None
            or receipt.operation != pending.stage
            or receipt.request_artifact["sha256"] != pending.request_sha256
            or bundle.request.get("transport") != TRANSPORT):
        raise ValueError("Subscription receipt differs from reservation")
    usage = bundle.outcome["observation"]["usage"]
    if usage != receipt.usage:
        raise ValueError("Subscription usage mismatch")
    return budget.settle(reservation_sha256=pending.sha256,
                         receipt_sha256=bundle.receipt_artifact["sha256"],
                         input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                         cost_usd=None, outcome=receipt.status)
