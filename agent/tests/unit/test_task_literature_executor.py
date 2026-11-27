"""Synthetic full-lane execution with native receipts and no legacy decisions."""

import json
import xml.etree.ElementTree as ET
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.task_literature_executor import execute_task_literature_plan
from pca_research_agent.coordinator.task_network_calls import (
    TaskNetworkCaller,
    TaskNetworkTransportError,
)
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient
from pca_research_agent.planning.runtime import PlanExecutionError, PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.planning.task_literature_plan import build_task_literature_plan
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeClient,
    _FakeResponse,
)
from tests.unit.test_claim_direction_screening import SUPPORT_SPAN
from tests.unit.test_scientific_literature_flow import ScientificSDK
from tests.unit.test_scientific_scope import reviewed


def prepared(tmp_path, *, all_bad=False):
    caller, _, bundle, _, _ = reviewed(tmp_path)
    plan = build_task_literature_plan(runs_root=caller.root, task_id=caller.task_id,
                                      decomposition_bundle_id=bundle.decomposition_bundle_id,
                                      schema_version="6.1.0")
    ResearchPlanStore(caller.root).persist(plan)
    qid = plan.evidence_plan_authorization["delivery_scope"]["included_literature_nodes"][0]
    raw = _esearch("111")
    raw["esearchresult"]["querytranslation"] = '"SPOP"[Title/Abstract]'
    xml = ET.fromstring(_efetch_xml(
        "111", publication_types=("Retracted Publication",) if all_bad else ("Journal Article",),
    ))
    abstract = ET.SubElement(xml.find(".//Article"), "Abstract")
    ET.SubElement(abstract, "AbstractText").text = SUPPORT_SPAN
    fake = _FakeClient([_FakeResponse(200, content=json.dumps(raw).encode()),
                        _FakeResponse(200, content=json.dumps(_esummary("111")).encode()),
                        _FakeResponse(200, content=ET.tostring(xml))])
    network = TaskNetworkCaller(
        runs_root=caller.root, task_id=caller.task_id, email="synthetic@example.org",
        client=GlobalNCBIHTTPClient(runs_root=caller.root, client=fake,
                                    wall_clock=lambda: 100000.0, sleep=lambda _: None),
    )
    sdk = ScientificSDK()
    caller.client = sdk
    return caller, network, plan, {qid: {"query": "SPOP[Title/Abstract]", "retmax": 20, "sort": "relevance"}}, sdk, fake


@pytest.mark.parametrize("all_bad", [False, True])
def test_native_executor_runs_and_replays_without_duplicate_calls(tmp_path, all_bad):
    caller, network, plan, queries, sdk, fake = prepared(tmp_path, all_bad=all_bad)
    result = execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert result["status"] == "ALL_LITERATURE_LANES_ACCOUNTED"
    assert result["coverage"]["executed_work_node_count"] == (2 if all_bad else 4)
    assert not result["report_authorized"] and not result["task_completion_authorized"]
    assert len(fake.calls) == 3 and len(sdk.calls) == (0 if all_bad else 6)
    assert execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries) == result
    assert len(fake.calls) == 3 and len(sdk.calls) == (0 if all_bad else 6)
    with caller.control.read_state(caller.task_id) as state:
        assert all("DECIDE" not in (e.action_type.value if e.action_type else "") for e in state.events)
    changed = deepcopy(queries)
    changed[next(iter(changed))]["query"] = "AR[Title/Abstract]"
    with pytest.raises(ValueError, match="replaced or repeated"):
        execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=changed)
    assert len(fake.calls) == 3 and len(sdk.calls) == (0 if all_bad else 6)


@pytest.mark.parametrize("kind", ["missing", "foreign", "retmax", "grammar"])
def test_invalid_query_set_stops_before_io(tmp_path, kind):
    caller, network, plan, queries, sdk, fake = prepared(tmp_path)
    qid = next(iter(queries))
    if kind == "missing":
        queries = {}
    elif kind == "foreign":
        queries["foreign"] = deepcopy(queries[qid])
    elif kind == "retmax":
        queries[qid]["retmax"] = 21
    else:
        queries[qid]["query"] = "unfielded natural language"
    with pytest.raises(ValueError):
        execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert not fake.calls and not sdk.calls


def test_interrupted_outcome_binding_recovers_without_retrieval_or_models(tmp_path, monkeypatch):
    caller, network, plan, queries, sdk, fake = prepared(tmp_path)
    bind = caller.control.bind_literature_outcome
    def interrupted(*args, **kwargs):
        raise RuntimeError("synthetic interruption after scientific terminals")
    monkeypatch.setattr(caller.control, "bind_literature_outcome", interrupted)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert len(fake.calls) == 3 and len(sdk.calls) == 6
    monkeypatch.setattr(caller.control, "bind_literature_outcome", bind)
    result = execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert result["status"] == "ALL_LITERATURE_LANES_ACCOUNTED"
    assert len(fake.calls) == 3 and len(sdk.calls) == 6


@pytest.mark.parametrize("stage", ["network", "model"])
def test_landed_receipt_is_recovered_before_open_scope_checks(tmp_path, monkeypatch, stage):
    caller, network, plan, queries, sdk, fake = prepared(tmp_path)
    store = network.control if stage == "network" else caller.control
    method = "settle_network_call" if stage == "network" else "settle_call"
    settle = getattr(store, method)
    def interrupted(*args, **kwargs):
        raise RuntimeError("synthetic receipt landed before interruption")
    monkeypatch.setattr(store, method, interrupted)
    with pytest.raises(RuntimeError, match="receipt landed"):
        execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert len(fake.calls) == (1 if stage == "network" else 3)
    assert len(sdk.calls) == (0 if stage == "network" else 1)
    monkeypatch.setattr(store, method, settle)
    result = execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert result["status"] == "ALL_LITERATURE_LANES_ACCOUNTED"
    assert len(fake.calls) == 3 and len(sdk.calls) == 6


def test_old_plan_stays_non_executable_and_new_plan_cannot_start_analysis(tmp_path):
    caller, network, plan, queries, sdk, fake = prepared(tmp_path)
    old = build_task_literature_plan(
        runs_root=caller.root, task_id=caller.task_id,
        decomposition_bundle_id=plan.evidence_plan_authorization["decomposition_bundle_id"],
    )
    ResearchPlanStore(caller.root).persist(old)
    assert old.schema_version == "6.0.0" and not old.can_execute
    assert plan.schema_version == "6.1.0" and plan.can_execute and plan.plan_id != old.plan_id
    with pytest.raises(ValueError, match="executable native v6.1"):
        execute_task_literature_plan(caller=caller, network=network, plan_id=old.plan_id, queries=queries)
    with pytest.raises(PlanExecutionError, match="AnalysisAttempts"):
        PlanExecutionStore(caller.root).start_attempt(plan=plan, work_node_id=plan.nodes[0].work_node_id)
    assert not fake.calls and not sdk.calls


def test_unknown_network_outcome_never_retries_through_task_entry(tmp_path, monkeypatch):
    caller, network, plan, queries, sdk, fake = prepared(tmp_path)
    calls = []
    def unknown(*args, **kwargs):
        calls.append(1)
        raise TimeoutError("synthetic unknown remote outcome")
    monkeypatch.setattr(fake, "get", unknown)
    with pytest.raises(TaskNetworkTransportError):
        execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    with pytest.raises(ValueError, match="unresolved"):
        execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    assert len(calls) == 1 and not sdk.calls
