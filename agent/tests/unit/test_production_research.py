"""Production boundaries and wiring with synthetic credentials; no real I/O."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta

import pytest

from pca_research_agent.cli import main
from pca_research_agent.coordinator import production_research as runtime
from pca_research_agent.coordinator.store import ResearchTaskControlStoreError
from pca_research_agent.coordinator.task_boundary_confirmation import (
    packet_sha256,
    prepare_confirmation_packet,
)
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
from pca_research_agent.decomposition.front_door import prepare_research
from pca_research_agent.providers import production_profile as profiles
from tests.unit.test_claim_gated_front_door import ANSWERS, QUESTION


@pytest.fixture(autouse=True)
def fixed_profile_clock(monkeypatch):
    class Clock:
        @staticmethod
        def now(tz):
            return datetime(2026, 9, 18, tzinfo=UTC)
    monkeypatch.setattr(profiles, "datetime", Clock)


def prepared(tmp_path, ceiling=20):
    reference = tmp_path / "synthetic.tsv"
    reference.write_text("hgnc_id\tsymbol\tstatus\nHGNC:999\tSPOP\tApproved\n")
    symbols = HGNCApprovedSymbols(reference, expected_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
    draft = prepare_research(QUESTION, answer_rounds=ANSWERS, symbols=symbols, cost_ceiling_usd=ceiling)
    envelope = profiles.production_envelope(draft, task_id="synthetic-production")
    packet = prepare_confirmation_packet(draft, envelope, symbols=symbols)
    root = tmp_path / "runs"
    control = TaskBudgetControlStore(root)
    control.start_session(task_id=envelope.task_id, raw_request=QUESTION)
    control.confirm_task_boundary(envelope.task_id, packet, expected_sha256=packet_sha256(packet),
                                  researcher_id="synthetic-fixture", symbols=symbols)
    control.bind_envelope(envelope.task_id, envelope)
    return root, envelope.task_id


def test_profile_bounds_prices_freshness_and_cache_rejection():
    profile = profiles.load_production_profile()
    with pytest.raises(ValueError, match="refresh"):
        profiles.validate_profile(profile, today=date.fromisoformat(profile["refresh_after"]) + timedelta(days=1))
    for key, value in (("maximum_input_tokens", 1), ("maximum_output_tokens", True),
                       ("reservation_input_usd_per_million", float("nan")),
                       ("reservation_output_usd_per_million", 1)):
        changed = deepcopy(profile)
        changed[key] = value
        with pytest.raises(ValueError):
            profiles.DocumentedModelInputBound(changed)
    bound = profiles.DocumentedModelInputBound(profile)
    body = {"model": profile["model"], "instructions": "fixture", "input": [], "reasoning": {"effort": "medium"},
            "max_output_tokens": 8192, "text": {}, "store": False, "truncation": "disabled",
            "service_tier": "default", "prompt_cache_options": {"mode": "explicit"}}
    assert bound({"request_body": body}) == 922000
    body["input"] = [{"prompt_cache_breakpoint": {"mode": "explicit"}}]
    with pytest.raises(ValueError, match="breakpoints"):
        bound({"request_body": body})


def test_readiness_does_not_confuse_credentials_with_authority(tmp_path, monkeypatch):
    with pytest.raises((ValueError, ResearchTaskControlStoreError)):
        runtime.production_readiness(runs_root=tmp_path / "empty", task_id="unconfirmed", environ={})
    root, task = prepared(tmp_path)
    missing = runtime.production_readiness(runs_root=root, task_id=task, environ={})
    assert missing["missing"] == ["OPENAI_API_KEY", "NCBI_EMAIL"]
    ready = runtime.production_readiness(runs_root=root, task_id=task,
                                          environ={"OPENAI_API_KEY": "synthetic-secret", "NCBI_EMAIL": "fixture@example.invalid"})
    assert ready["status"] == "LOCAL_PREREQUISITES_PRESENT"
    assert not ready["account_access_verified"] and not ready["live_execution_started"]
    assert "synthetic-secret" not in json.dumps(ready)
    assert ready["provider_profile"]["maximum_reserved_usd_per_call"] == pytest.approx(7.62176)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert runtime.execute_production_research(runs_root=root, task_id=task)["status"] == "BLOCKED"


def test_small_budget_does_not_silently_expand(tmp_path):
    root, task = prepared(tmp_path, ceiling=1)
    result = runtime.production_readiness(runs_root=root, task_id=task, environ={})
    assert "SUFFICIENT_CONFIRMED_RESERVATION_CEILING" in result["missing"]
    assert TaskBudgetControlStore(root).budget(task).envelope.cost_ceiling_usd == 1


def test_real_factory_wires_only_confirmed_task_with_owned_clients(tmp_path, monkeypatch):
    import httpx
    import openai

    root, task = prepared(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret")
    monkeypatch.setenv("NCBI_EMAIL", "fixture@example.invalid")
    opened, closed = [], []

    class Client:
        max_retries = 0
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            opened.append(self)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            closed.append(self)
    monkeypatch.setattr(httpx, "Client", Client)
    monkeypatch.setattr(openai, "OpenAI", Client)

    def execute(**kwargs):
        assert kwargs["caller"].task_id == kwargs["network"].task_id == task
        assert kwargs["caller"].config.max_retries == 0
        assert kwargs["caller"].config.prompt_cache_mode == "explicit"
        assert kwargs["caller"].client.kwargs["base_url"] == "https://api.openai.com/v1"
        return {"status": "SYNTHETIC_WIRING_ONLY"}
    monkeypatch.setattr(runtime, "execute_confirmed_research", execute)
    assert runtime.execute_production_research(runs_root=root, task_id=task)["status"] == "SYNTHETIC_WIRING_ONLY"
    assert len(opened) == 3 and closed == list(reversed(opened))
    assert opened[0].kwargs == opened[2].kwargs == {"trust_env": False, "follow_redirects": False}


def test_cli_resume_is_read_only_by_default_and_sanitizes_errors(tmp_path, monkeypatch, capsys):
    calls = []
    root, task_id = prepared(tmp_path)
    monkeypatch.setattr(runtime, "production_readiness", lambda **kw: calls.append("check") or {"status": "BLOCKED"})
    monkeypatch.setattr(runtime, "execute_production_research", lambda **kw: (_ for _ in ()).throw(RuntimeError("synthetic-secret")))
    args = ["resume-confirmed-research", "--task-id", task_id, "--runs-root", str(root)]
    assert main(args) == 2 and calls == ["check"]
    capsys.readouterr()
    assert main([*args, "--execute"]) == 2
    assert "synthetic-secret" not in capsys.readouterr().out
    assert main(["research", QUESTION, "--execute-confirmed"]) == 2


def test_production_cache_option_reaches_native_wire_and_receipt(tmp_path):
    from pca_research_agent.coordinator.task_query_planning import plan_literature_queries
    from tests.unit.test_task_literature_executor import prepared as prepare_executor
    from tests.unit.test_task_query_planning import Planner

    caller, _, plan, _, _, _ = prepare_executor(tmp_path)
    caller.config = profiles.ProductionProviderConfig(**asdict(caller.config))
    client = Planner()
    caller.client = client
    result = plan_literature_queries(caller, plan_id=plan.plan_id)
    assert client.calls[0]["prompt_cache_options"] == {"mode": "explicit"}
    assert plan_literature_queries(caller, plan_id=plan.plan_id) == result
    assert len(client.calls) == 1


def test_cli_can_prepare_production_packet_without_credentials_or_execution(tmp_path, capsys):
    reference = tmp_path / "reference.tsv"
    reference.write_text("hgnc_id\tsymbol\tstatus\nHGNC:999\tSPOP\tApproved\n")
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(ANSWERS))
    assert main(["research", QUESTION, "--answers-file", str(answers), "--production-profile",
                 "--cost-ceiling-usd", "20", "--hgnc-snapshot", str(reference),
                 "--hgnc-sha256", hashlib.sha256(reference.read_bytes()).hexdigest()]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "AWAITING_TASK_BOUNDARY_CONFIRMATION"
    assert result["confirmation_packet"]["model_envelope"]["model"] == "gpt-5.6-sol"
    assert result["confirmation_packet_sha256"] == packet_sha256(result["confirmation_packet"])


def test_profile_expiry_guard_uses_current_date_when_today_is_omitted(monkeypatch):
    profile = profiles.load_production_profile(today=date(2026, 9, 18))
    expired = date.fromisoformat(profile["refresh_after"]) + timedelta(days=1)

    class ExpiredClock:
        @staticmethod
        def now(tz):
            return datetime.combine(expired, datetime.min.time(), tzinfo=tz)

    monkeypatch.setattr(profiles, "datetime", ExpiredClock)
    with pytest.raises(ValueError, match="Pinned production pricing/limits require a source refresh"):
        profiles.load_production_profile()
