"""Entry routing only; mocked downstream stages do not establish live readiness."""
from datetime import date
from types import SimpleNamespace

import pytest

from pca_research_agent.coordinator import (
    literature_scope_review,
    task_graph_review,
    task_query_planning,
)
from pca_research_agent.coordinator import task_report_execution as runtime
from pca_research_agent.coordinator.subscription_research import (
    subscription_profile,
    validate_subscription_envelope,
)
from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from pca_research_agent.planning import task_literature_plan
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.providers.scientific_contracts import SCIENTIFIC_CONTRACTS
from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore


@pytest.mark.parametrize("version", ["1.6.0", "1.7.0"])
@pytest.mark.parametrize("accepted", [False, True])
def test_exact_boundary_routes_review_without_full_graph_promotion(tmp_path, monkeypatch, version, accepted):
    control = SimpleNamespace(confirmed_boundary=lambda _: {"packet": {"schema_version": version}},
                              _runs_root=tmp_path)
    caller = SimpleNamespace(task_id="entry", root=tmp_path, control=control)
    network = SimpleNamespace(task_id="entry", control=control)
    monkeypatch.setattr(ResearchTaskTerminalDecisionStore, "load_current", lambda *a, **k: None)
    monkeypatch.setattr(ResearchTaskTerminalDecisionStore, "ensure_terminal_inventory_consistent", lambda *a, **k: None)
    seen = []

    def review(kind):
        seen.append(kind)
        if kind == "scope":
            return {"status": "APPROVE_SCOPED_LITERATURE" if accepted else "REVISE_SCOPE",
                    "provider_call_id": "provider_call_subscription_" + "a" * 32,
                    "full_question_approved": False}
        return {"status": "APPROVED" if accepted else "REVISE", "decomposition_bundle_id": "old"}

    monkeypatch.setattr(literature_scope_review, "review_confirmed_literature_scope", lambda c: review("scope"))
    monkeypatch.setattr(task_graph_review, "review_confirmed_task_graph", lambda c: review("graph"))

    def build(**kwargs):
        seen.append(kwargs["decomposition_bundle_id"])
        assert caller.authorize_request.decomposition_bundle_id == kwargs["decomposition_bundle_id"]
        return SimpleNamespace(plan_id="plan")

    monkeypatch.setattr(task_literature_plan, "build_task_literature_plan", build)
    monkeypatch.setattr(ResearchPlanStore, "persist", lambda *a: None)
    monkeypatch.setattr(task_query_planning, "plan_literature_queries", lambda *a, **k: {"queries": []})
    monkeypatch.setattr(runtime, "execute_to_researcher_review", lambda **k: {"status": "SYNTHETIC_END"})
    result = runtime.execute_confirmed_research(caller=caller, network=network)
    assert seen[0] == ("scope" if version == "1.7.0" else "graph")
    if accepted:
        assert seen[1] == ("scope_source_" + "a" * 32 if version == "1.7.0" else "old")
        assert result["status"] == "SYNTHETIC_END"
        assert ("literature_scope_review" in result) == (version == "1.7.0")
    else:
        assert len(seen) == 1 and result["status"].startswith("BLOCKED_BY_")
        assert not result["report_authorized"] and not result["research_task_completed"]


def test_subscription_scope_stage_requires_exact_version():
    profile = subscription_profile(today=date(2026, 9, 18))
    quote = profile["comparison_quote"]
    envelope = SimpleNamespace(cost_control_semantics=profile["usage_control"], model=profile["model"],
        pricing_sha256=packet_sha256(profile), input_price_per_million=quote["reservation_input_usd_per_million"],
        output_price_per_million=quote["reservation_output_usd_per_million"],
        stages=("literature_scope_review", *SCIENTIFIC_CONTRACTS))
    validate_subscription_envelope(envelope, profile, boundary_version="1.7.0")
    with pytest.raises(ValueError):
        validate_subscription_envelope(envelope, profile)
    envelope.stages += ("scientific_review",)
    with pytest.raises(ValueError):
        validate_subscription_envelope(envelope, profile, boundary_version="1.7.0")
