"""Local process and synthetic protocol checks; never launches Codex."""
import json
import sys
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from pca_research_agent.coordinator.model_budget_receipts import reserve_provider_request
from pca_research_agent.coordinator.subscription_research import (
    selected_entry,
    subscription_envelope,
    subscription_profile,
)
from pca_research_agent.providers.codex_subscription import (
    SEMANTICS,
    TRANSPORT,
    CodexSubscriptionTransport,
    SubscriptionConfig,
    SubscriptionTransportError,
    _run_bounded,
    invocation,
    parse_events,
    subscription_readiness,
)
from pca_research_agent.providers.openai_responses import ProviderCallStoreError
from pca_research_agent.providers.subscription_receipts import SubscriptionCallStore
from pca_research_agent.runtime.model_budget import TaskModelBudget
from tests.unit.test_subscription_native import prepared, raw_result
from tests.unit.test_task_boundary_confirmation import setup


@pytest.mark.parametrize("reason,expected", [
    ("ValidationError", "BLOCKED_BY_MODEL_OUTPUT"),
    ("TimeoutError", "BLOCKED_BY_SUBSCRIPTION_TRANSPORT"),
])
def test_research_entry_returns_blocked_without_retry(tmp_path, monkeypatch, reason, expected):
    from pca_research_agent.coordinator import subscription_research as entry
    calls = []
    monkeypatch.setattr(entry, "subscription_task_readiness", lambda **kw: {"status": "LOCAL_PREREQUISITES_PRESENT"})
    monkeypatch.setattr(entry, "subscription_profile", lambda: {"maximum_input_tokens_soft_stop": 100})
    monkeypatch.setattr(entry.shutil, "which", lambda _: "/synthetic/codex")
    for name in ("SubscriptionScientificCaller", "CodexSubscriptionTransport",
                 "ConfirmedScientificScope", "TaskNetworkCaller", "GlobalNCBIHTTPClient"):
        monkeypatch.setattr(entry, name, lambda *a, **kw: object())
    monkeypatch.setenv("NCBI_EMAIL", "synthetic@example.invalid")
    def failed(**kw):
        calls.append(kw)
        raise SubscriptionTransportError(b'private-untrusted-output', exit_code=0, reason=reason)
    monkeypatch.setattr(entry, "execute_confirmed_research", failed)
    result = entry.execute_subscription_research(runs_root=tmp_path, task_id="synthetic")
    assert result["status"] == expected and len(calls) == 1
    assert result["accounting_status"] == "UNRESOLVED_NOT_SETTLED"
    assert not result["automatic_retry"] and not result["report_authorized"]
    assert 'private-untrusted-output' not in json.dumps(result)


@pytest.mark.parametrize("value", [-1, True, 1.5, "0", None])
def test_invalid_cache_write_usage_is_rejected(value):
    events = [json.loads(row) for row in raw_result({})["raw_jsonl"].splitlines()]
    events[-1]["usage"]["cache_write_input_tokens"] = value
    with pytest.raises(ValueError, match="cache-write"):
        parse_events("\n".join(json.dumps(row) for row in events).encode(), exit_code=0)


def test_unknown_usage_counter_is_not_silently_dropped():
    events = [json.loads(row) for row in raw_result({})["raw_jsonl"].splitlines()]
    events[-1]["usage"]["unknown_tokens"] = 0
    with pytest.raises(ValueError, match="Unknown usage"):
        parse_events("\n".join(json.dumps(row) for row in events).encode(), exit_code=0)


@pytest.mark.parametrize("stamp,valid", [("2026-09-19T06:00:00Z", True), ("not-a-date", False)])
def test_transport_enforces_output_formats(tmp_path, monkeypatch, stamp, valid):
    from pca_research_agent.providers import codex_subscription as module

    monkeypatch.setattr(module, "subscription_readiness", lambda config: {})
    output = {"observed_at": stamp}
    raw = raw_result(output)["raw_jsonl"].encode()
    config = SubscriptionConfig(executable="/synthetic/codex")
    transport = CodexSubscriptionTransport(
        config, workspace=tmp_path, runner=lambda *args: (raw, 0),
    )
    request = {
        "transport": TRANSPORT,
        "request_body": {
            "model": config.model, "reasoning": {"effort": config.reasoning_effort},
            "instructions": "Synthetic format test",
            "output_schema": {"type": "object", "properties": {
                "observed_at": {"type": "string", "format": "date-time"}},
                "required": ["observed_at"], "additionalProperties": False},
        },
        "input_payload": {},
        "stop_at_utc": (datetime.now(UTC) + timedelta(seconds=60)).isoformat(),
    }
    if valid:
        assert transport.execute(request)["parsed_output"] == output
    else:
        with pytest.raises(SubscriptionTransportError) as caught:
            transport.execute(request)
        assert caught.value.diagnostic["reason"] == "ValidationError"


@pytest.mark.parametrize("status,code", [("Logged in using an API key", 0), ("Logged in using ChatGPT", 1), ("Not logged in", 0)])
def test_auth_rejects_anything_except_successful_chatgpt(status, code):
    def runner(command, **kwargs):
        assert command[-2:] == ["login", "status"]
        assert "OPENAI_API_KEY" not in kwargs["env"]
        return SimpleNamespace(stdout="", stderr=status, returncode=code)
    with pytest.raises(ValueError, match="fallback"):
        subscription_readiness(SubscriptionConfig(executable="/synthetic/codex"), runner=runner)


def test_bounded_process_drains_large_stdin():
    raw, code = _run_bounded([sys.executable, "-c", "import sys; data=sys.stdin.buffer.read(); print(len(data))"], b"a"*200000, 5)
    assert code == 0 and raw == b"200000\n"


def test_nonzero_exit_preserves_private_stderr_without_exposing_it():
    with pytest.raises(SubscriptionTransportError) as caught:
        _run_bounded([sys.executable, "-c", "import sys; print('private failure',file=sys.stderr); sys.exit(1)"], b"x", 5)
    diagnostic = caught.value.diagnostic
    assert diagnostic["reason"] == "NONZERO_EXIT" and diagnostic["exit_code"] == 1
    assert bytes.fromhex(diagnostic["stderr_hex"]) == b"private failure\n"
    assert "private failure" not in str(caught.value)


def test_invocation_uses_valid_nonzero_skill_limit_and_skips_host_discovery(tmp_path):
    args = invocation(SubscriptionConfig(executable="/synthetic/codex"), tmp_path, tmp_path / "schema")
    assert "skills.max_context_tokens=1" in args
    index = args.index("--enable")
    assert args[index+1] == "skip_host_skill_discovery"
    assert "suppress_unstable_features_warning=true" in args


def _diagnostic(message, index=0):
    return {"type": "item.completed", "item": {
        "id": f"item_{index}", "type": "error", "message": message}}


CODE_MODE_NOTICE = (
    "Code Mode is unavailable because code-mode host is disabled. "
    "Code mode will fail closed; enable `features.code_mode_host` and install `codex-code-mode-host`."
)
SKILL_NOTICE = (
    "Exceeded skills context budget. All skill descriptions were removed and "
    "42 additional skills were not included in the model-visible skills list."
)


def test_known_startup_diagnostics_remain_in_verified_observation():
    rows = [json.loads(line) for line in raw_result({})["raw_jsonl"].splitlines()]
    rows.insert(1, _diagnostic(CODE_MODE_NOTICE))
    rows.insert(3, _diagnostic(SKILL_NOTICE, 1))
    result = parse_events(json.dumps(rows[0]).encode() + b"\n" +
                          "\n".join(json.dumps(r) for r in rows[1:]).encode(), exit_code=0)
    assert [d["code"] for d in result["startup_diagnostics"]] == ["CODE_MODE_DISABLED", "SKILLS_EXCLUDED"]
    assert result["usage"]["output_tokens"] == 50
    assert "startup_diagnostics" not in parse_events(raw_result({})["raw_jsonl"].encode(), exit_code=0)


def test_native_receipt_replays_known_diagnostics_without_new_call(tmp_path, monkeypatch):
    from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
    from pca_research_agent.providers import subscription_receipts as receipts
    from pca_research_agent.providers.codex_subscription import (
        SCHEMA_PROJECTION,
        subscription_wire_schema,
    )

    caller, client = prepared(tmp_path)
    original_execute = client.execute
    def with_diagnostics(request):
        result = original_execute(request)
        rows = [json.loads(line) for line in result["raw_jsonl"].splitlines()]
        rows.insert(1, _diagnostic(CODE_MODE_NOTICE))
        rows.insert(3, _diagnostic(SKILL_NOTICE, 1))
        result["raw_jsonl"] = "\n".join(json.dumps(r) for r in rows)
        result["observation"] = parse_events(result["raw_jsonl"].encode(), exit_code=0)
        result["wire_schema"] = subscription_wire_schema(request["request_body"]["output_schema"])
        result["wire_schema_projection"] = SCHEMA_PROJECTION
        return result
    client.execute = with_diagnostics
    result = review_confirmed_task_graph(caller)
    assert result["status"] == "APPROVED"
    assert review_confirmed_task_graph(caller) == result
    assert len(client.calls) == 1
    bundle = caller.providers.load(task_id=caller.task_id, call_id=result["provider_call_id"])
    assert len(bundle.outcome["observation"]["startup_diagnostics"]) == 2
    assert caller.control.budget(caller.task_id).settlements[0].reported_cost_usd is None
    with monkeypatch.context() as patch:
        patch.setattr(receipts, "subscription_wire_schema", lambda schema, **kwargs: {"type": "null"})
        with pytest.raises(ProviderCallStoreError, match="wire schema"):
            caller.providers.load(task_id=caller.task_id, call_id=result["provider_call_id"])


@pytest.mark.parametrize("mutation", ["unknown", "suffix", "duplicate", "extra_field",
    "before_thread", "after_output", "after_complete", "failed_turn", "missing_usage", "tool"])
def test_diagnostic_exception_never_admits_unknown_error_or_incomplete_turn(mutation):
    rows = [json.loads(line) for line in raw_result({})["raw_jsonl"].splitlines()]
    notice = _diagnostic(CODE_MODE_NOTICE)
    if mutation == "unknown":
        notice["item"]["message"] = "Network error"
    elif mutation == "suffix":
        notice["item"]["message"] += " Tool executed."
    elif mutation == "extra_field":
        notice["item"]["tool_result"] = "untrusted"
    elif mutation == "tool":
        notice["item"]["type"] = "command_execution"
    location = {"before_thread": 0, "after_output": 3, "after_complete": 4}.get(mutation, 1)
    rows.insert(location, notice)
    if mutation == "duplicate":
        rows.insert(2, _diagnostic(CODE_MODE_NOTICE, 1))
    elif mutation == "failed_turn":
        rows[-1] = {"type": "turn.failed", "error": {"message": "schema rejected"}}
    elif mutation == "missing_usage":
        rows[-1].pop("usage")
    with pytest.raises((TypeError, ValueError)):
        parse_events("\n".join(json.dumps(r) for r in rows).encode(), exit_code=0)


@pytest.mark.parametrize("values,valid", [(["node-a", "node-b"], True), (["node-a", "node-a"], False)])
def test_wire_projection_preserves_full_local_uniqueness_check(tmp_path, monkeypatch, values, valid):
    from pca_research_agent.providers import codex_subscription as module

    monkeypatch.setattr(module, "subscription_readiness", lambda config: {})
    schema = {"type": "object", "properties": {"affected_node_ids": {
        "type": "array", "items": {"type": "string"}, "uniqueItems": True}},
        "required": ["affected_node_ids"], "additionalProperties": False}
    original = json.dumps(schema, sort_keys=True)
    def runner(args, prompt, timeout):
        wire = json.loads(Path(args[args.index("--output-schema")+1]).read_text())
        assert "uniqueItems" not in wire["properties"]["affected_node_ids"]
        assert wire["additionalProperties"] is False
        return raw_result({"affected_node_ids": values})["raw_jsonl"].encode(), 0
    config = SubscriptionConfig(executable="/synthetic/codex")
    request = {"transport": TRANSPORT, "request_body": {"model": config.model,
        "reasoning": {"effort": config.reasoning_effort}, "instructions": "Fixture only",
        "output_schema": schema}, "input_payload": {},
        "stop_at_utc": (datetime.now(UTC) + timedelta(seconds=60)).isoformat()}
    transport = CodexSubscriptionTransport(config, workspace=tmp_path, runner=runner)
    if valid:
        result = transport.execute(request)
        assert result["parsed_output"]["affected_node_ids"] == values
        assert result["wire_schema_projection"] == "SUBSCRIPTION_SCHEMA_SUBSET_V2"
        assert "uniqueItems" not in result["wire_schema"]["properties"]["affected_node_ids"]
    else:
        with pytest.raises(SubscriptionTransportError) as caught:
            transport.execute(request)
        assert caught.value.diagnostic["reason"] == "ValidationError"
    assert json.dumps(schema, sort_keys=True) == original


def test_actual_scientific_contracts_project_to_closed_required_wire_objects():
    from pca_research_agent.providers.codex_subscription import subscription_wire_schema
    from pca_research_agent.providers.scientific_contracts import SCIENTIFIC_CONTRACTS
    from pca_research_agent.providers.subscription_receipts import subscription_contract

    root = Path(__file__).resolve().parents[2] / "schemas"
    def inspect(value):
        if not isinstance(value, dict):
            return
        assert set(value) <= {"$defs", "$ref", "type", "properties", "required",
                              "additionalProperties", "items", "enum", "const", "anyOf"}
        if value.get("type") == "object":
            assert value["additionalProperties"] is False
            assert set(value.get("required", [])) == set(value.get("properties", {}))
        for key, child in value.items():
            if key in {"properties", "$defs"}:
                for subschema in child.values():
                    inspect(subschema)
            elif isinstance(child, list):
                for subschema in child:
                    inspect(subschema)
            elif isinstance(child, dict):
                inspect(child)
    for operation in ("scientific_review", *SCIENTIFIC_CONTRACTS):
        schema, _, _ = subscription_contract(operation, root)
        original = json.dumps(schema, sort_keys=True)
        projected = subscription_wire_schema(schema)
        assert projected["type"] == "object"
        inspect(projected)
        assert json.dumps(schema, sort_keys=True) == original


def test_query_host_literal_fields_declare_types_before_transport():
    from pca_research_agent.providers.codex_subscription import subscription_wire_schema
    from pca_research_agent.providers.subscription_receipts import subscription_contract

    root = Path(__file__).resolve().parents[2] / "schemas"
    schema, _, _ = subscription_contract("pubmed_query_plan", root)
    wire = subscription_wire_schema(schema)
    assert wire["properties"]["schema_version"] == {"type": "string", "const": "1.0.0"}
    assert "model_provenance" not in wire["properties"]  # Injected by native receipt code.
    host = json.loads((root / "pubmed_query_plan_host.schema.json").read_text())
    assert host["properties"]["model_provenance"]["properties"]["mode"] == {
        "type": "string", "const": "CODEX_HOST"}


def test_wire_union_relaxation_does_not_remove_local_exclusivity():
    from jsonschema import Draft202012Validator

    from pca_research_agent.providers.codex_subscription import subscription_wire_schema

    schema = {"type": "object", "properties": {"oneOf": {"oneOf": [
        {"type": "string"}, {"type": "string", "enum": ["overlap"]}]}},
        "required": ["oneOf"], "additionalProperties": False}
    original = json.dumps(schema, sort_keys=True)
    wire = subscription_wire_schema(schema)
    assert "oneOf" in wire["properties"]  # Field names are not schema keywords.
    assert "anyOf" in wire["properties"]["oneOf"]
    assert Draft202012Validator(wire).is_valid({"oneOf": "overlap"})
    assert not Draft202012Validator(schema).is_valid({"oneOf": "overlap"})
    assert Draft202012Validator(schema).is_valid({"oneOf": "distinct"})
    assert json.dumps(schema, sort_keys=True) == original
    with pytest.raises(ValueError, match="Mixed schema unions"):
        subscription_wire_schema({"oneOf": [], "anyOf": []})


def test_timeout_kills_child_and_keeps_private_diagnostic():
    with pytest.raises(SubscriptionTransportError) as caught:
        _run_bounded([sys.executable, "-c", "import time; print('started',flush=True); time.sleep(10)"], b"x", 0.2)
    assert caught.value.diagnostic["reason"] == "TimeoutError"
    assert bytes.fromhex(caught.value.diagnostic["stdout_hex"]) == b"started\n"
    assert "started" not in str(caught.value)


@pytest.mark.parametrize("mutation", ["missing_usage", "bool_usage", "tool", "duplicate", "truncated", "nonzero"])
def test_bad_streams_never_become_success(mutation):
    rows = [json.loads(line) for line in raw_result({})["raw_jsonl"].splitlines()]
    code = 0
    if mutation == "missing_usage":
        rows[-1].pop("usage")
    elif mutation == "bool_usage":
        rows[-1]["usage"]["input_tokens"] = True
    elif mutation == "tool":
        rows[2]["item"]["type"] = "command_execution"
    elif mutation == "duplicate":
        rows.append(rows[-1])
    elif mutation == "truncated":
        rows.pop()
    else:
        code = 1
    with pytest.raises((TypeError, ValueError)):
        parse_events("\n".join(json.dumps(r) for r in rows).encode(), exit_code=code)


def test_subscription_envelope_cannot_fall_back_to_api_request(tmp_path):
    _, packet, _ = setup(tmp_path)
    envelope = subscription_envelope(packet["front_door"], today=date(2026, 9, 18))
    assert envelope.cost_control_semantics == SEMANTICS
    with pytest.raises(ValueError, match="API request"):
        reserve_provider_request(TaskModelBudget(envelope), {}, input_token_ceiling=1000)
    assert subscription_profile(today=date(2026, 9, 18))["api_fallback"] is False


def test_resume_routes_subscription_without_touching_api(tmp_path, monkeypatch):
    from pca_research_agent.coordinator import production_research as api
    from pca_research_agent.coordinator import subscription_research as module
    caller, _ = prepared(tmp_path)
    calls = []
    monkeypatch.setattr(module, "subscription_task_readiness", lambda **kwargs: calls.append("subscription") or {})
    def forbidden(**kwargs):
        raise AssertionError("API path must not be reached")
    monkeypatch.setattr(api, "production_readiness", forbidden)
    selected_entry(runs_root=caller.root, task_id=caller.task_id)
    assert calls == ["subscription"]


def test_subscription_receipt_rejects_symlinked_parent(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    (root / "task").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProviderCallStoreError, match="symlink"):
        SubscriptionCallStore(root).load(task_id="task", call_id="provider_call_subscription_x")


def test_project_mcp_is_explicitly_disabled_and_other_config_blocks(tmp_path):
    config_dir = tmp_path / ".codex"
    config_dir.mkdir()
    config = config_dir / "config.toml"
    config.write_text('[mcp_servers.example]\ncommand="ignored"\n')
    call_dir = tmp_path / "work"
    call_dir.mkdir()
    args = invocation(SubscriptionConfig(executable="/synthetic/codex"), call_dir, call_dir / "schema")
    assert 'mcp_servers."example".enabled=false' in args
    assert 'mcp_servers."example".command="/usr/bin/false"' in args
    assert 'mcp_servers."example".args=[]' in args
    assert 'mcp_servers."example".required=false' in args
    config.write_text('model_provider="custom"\n')
    with pytest.raises(ValueError, match="Unreviewed"):
        invocation(SubscriptionConfig(executable="/synthetic/codex"), call_dir, call_dir / "schema")


def test_configuration_rejects_automatic_retries():
    config = SubscriptionConfig(executable="/synthetic/codex")
    with pytest.raises(ValueError):
        replace(config, max_retries=1)


def test_actual_chinese_association_question_does_not_compare_gene_to_endpoint():
    from pca_research_agent.decomposition.front_door import prepare_research

    result = prepare_research("SPOP 突变是否与前列腺癌根治术后的生化复发相关？")
    assert result["status"] == "NEEDS_CLARIFICATION"
    assert "comparator" in result["clarification_slots"]
    assert result["research_question_graph"]["intent"]["context"]["comparator"]["values"] == ()


def test_subscription_profile_keeps_the_clarification_form(capsys):
    from pca_research_agent.cli import main

    assert main(["research", "SPOP 突变是否与前列腺癌根治术后的生化复发相关？", "--subscription-profile"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "NEEDS_CLARIFICATION"
    assert result["requested_model_transport"] == "CODEX_SUBSCRIPTION"
    assert "comparator" in result["clarification_slots"]
    assert "confirmation_packet" not in result
