import json
import xml.etree.ElementTree as ET

import pytest

from pca_research_agent.coordinator.task_literature_executor import (
    execute_task_literature_plan,
    execute_task_literature_successor,
)
from tests.unit.test_citation_verification import _efetch_xml, _esearch, _esummary, _FakeResponse
from tests.unit.test_claim_direction_screening import SUPPORT_SPAN
from tests.unit.test_task_literature_executor import prepared


@pytest.mark.parametrize("eligible", [False, True])
def test_two_round_executor_keeps_history_and_counts_work_once(tmp_path, eligible):
    caller, network, plan, queries, sdk, fake = prepared(tmp_path, all_bad=True)
    old = execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    first = caller.control.network_calls(caller.task_id)[0]
    params = {"query": 'SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
              "retmax": 20, "sort": "pub_date"}
    ref = caller.control.authorize_search_successor(caller.task_id,
        source_receipt_sha256=first["receipt_sha256"], parameters=params,
        researcher_id="synthetic", approval="Synthetic successor test")
    raw = _esearch("222")
    raw["esearchresult"]["querytranslation"] = params["query"]
    xml = ET.fromstring(_efetch_xml("222", publication_types=("Journal Article",) if eligible else ("Retracted Publication",)))
    if eligible:
        ET.SubElement(ET.SubElement(xml.find(".//Article"), "Abstract"), "AbstractText").text = SUPPORT_SPAN
        create = sdk.create

        def create_for_second_record(**body):
            response = create(**body)
            response.output_text = response.output_text.replace('"111"', '"222"')
            return response

        sdk.create = create_for_second_record
    fake._responses.extend([
        _FakeResponse(200, content=json.dumps(raw).encode()),
        _FakeResponse(200, content=json.dumps(_esummary("222")).encode()),
        _FakeResponse(200, content=ET.tostring(xml)),
    ])
    result = execute_task_literature_successor(caller=caller, network=network, plan_id=plan.plan_id,
                                              authorization_sha256=ref["sha256"])
    assert result["coverage"]["search_round_count"] == 2
    assert result["coverage"]["work_node_count"] == old["coverage"]["work_node_count"]
    assert result["coverage"]["executed_work_node_count"] == (4 if eligible else 2)
    assert len(result["coverage"]["outcome_sources"]) == 2
    assert result["coverage"]["original_questions_answered_count"] == 0
    assert not result["report_authorized"]
    assert execute_task_literature_successor(caller=caller, network=network, plan_id=plan.plan_id,
                                           authorization_sha256=ref["sha256"]) == result
    assert len(fake.calls) == 6 and len(sdk.calls) == (6 if eligible else 0)
