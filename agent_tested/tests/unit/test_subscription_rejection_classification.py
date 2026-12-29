"""Definite schema rejection is not a success receipt or a retry permit."""
import json

import pytest

from pca_research_agent.providers.codex_subscription import (
    SubscriptionTransportError,
    schema_rejection_observation,
    subscription_failure_result,
    subscription_wire_schema,
    validate_subscription_wire_schema,
)


def rejection(*, code="invalid_json_schema", prefix=None):
    message = json.dumps({"status": 400, "error": {"type": "invalid_request_error",
        "code": code, "param": "text.format.schema", "message": "private provider detail"}})
    events = [*(prefix or []), {"type": "turn.failed", "error": {"message": message}}]
    return SubscriptionTransportError("\n".join(map(json.dumps, events)).encode(),
                                      exit_code=1, reason="NONZERO_EXIT")


def test_known_rejection_does_not_invent_settlement_or_retry():
    error = rejection()
    observed = schema_rejection_observation(error.diagnostic)
    assert observed["failure_kind"] == "PROVIDER_SCHEMA_REJECTED"
    assert not observed["usage_known"] and not observed["automatic_retry"]
    result = subscription_failure_result("synthetic", error)
    assert result["accounting_status"] == "UNRESOLVED_NOT_SETTLED"
    assert result["failure_kind"] == "PROVIDER_SCHEMA_REJECTED"
    assert not result["research_execution_authorized"]
    assert "private provider detail" not in json.dumps(result)


@pytest.mark.parametrize("event", [
    {"type": "turn.completed", "usage": {}},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "output"}},
    {"type": "item.started", "item": {"type": "command_execution"}},
])
def test_output_or_tool_activity_prevents_preflight_classification(event):
    assert schema_rejection_observation(rejection(prefix=[event]).diagnostic) is None


def test_other_failures_and_tampered_bytes_are_not_schema_rejection():
    assert schema_rejection_observation(rejection(code="other").diagnostic) is None
    error = rejection()
    error.diagnostic["stdout_sha256"] = "0" * 64
    assert schema_rejection_observation(error.diagnostic) is None


def test_projection_versions_keep_old_bytes_and_preserve_constant_meaning():
    schema = {"type": "object", "properties": {"version": {"const": "1.0.0"}}}
    old = subscription_wire_schema(schema, version="SUBSCRIPTION_SCHEMA_SUBSET_V1")
    new = subscription_wire_schema(schema)
    assert old == schema
    assert new["properties"]["version"] == {"const": "1.0.0", "type": "string"}
    assert schema == old  # Input is not mutated.


@pytest.mark.parametrize("keyword,value", [("const", "v1")])
def test_literal_types_checked_before_transport(keyword, value):
    schema = {"type": "object", "properties": {"version": {keyword: value}}}
    with pytest.raises(ValueError, match="#/properties/version"):
        validate_subscription_wire_schema(schema)
    schema["properties"]["version"]["type"] = "string"
    validate_subscription_wire_schema(schema)
