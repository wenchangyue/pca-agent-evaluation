"""Two-round source-to-report fixture, not biomedical evidence."""
import json
import xml.etree.ElementTree as ET

import tests.unit.test_claim_direction_screening as direction_fixture
import tests.unit.test_scientific_literature_flow as science_fixture
import tests.unit.test_task_literature_executor as executor_fixture
from pca_research_agent.coordinator.task_report_execution import execute_to_researcher_review
from tests.unit.test_abstract_report_provider_review import Reviewer
from tests.unit.test_citation_verification import _efetch_xml, _esearch, _esummary, _FakeResponse


def test_successor_reaches_final_report_review_without_repeating_calls(tmp_path, monkeypatch):
    span = direction_fixture.SUPPORT_SPAN + " In n = 494 tumors, P < 0.001."
    for module in (direction_fixture, science_fixture, executor_fixture):
        monkeypatch.setattr(module, "SUPPORT_SPAN", span)
    caller, network, plan, queries, sdk, fake = executor_fixture.prepared(tmp_path, all_bad=True)
    reviewer = Reviewer("APPROVE")

    class Client:
        max_retries = 0

        def __init__(self):
            self.responses = self

        def create(self, **body):
            if body["text"]["format"]["name"] == "abstract_report_review_candidate":
                return reviewer.create(**body)
            response = sdk.create(**body)
            response.output_text = response.output_text.replace('"111"', '"222"')
            return response

    caller.client = Client()
    args = {"caller": caller, "network": network, "plan_id": plan.plan_id, "queries": queries}
    old = execute_to_researcher_review(**args)
    assert old["admission"]["status"] == "NO_REPORT"
    first = caller.control.network_calls(caller.task_id)[0]
    params = {"query": 'SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
              "retmax": 20, "sort": "pub_date"}
    ref = caller.control.authorize_search_successor(caller.task_id,
        source_receipt_sha256=first["receipt_sha256"], parameters=params,
        researcher_id="synthetic", approval="Synthetic report continuation")
    raw = _esearch("222")
    raw["esearchresult"]["querytranslation"] = params["query"]
    xml = ET.fromstring(_efetch_xml("222"))
    ET.SubElement(ET.SubElement(xml.find(".//Article"), "Abstract"), "AbstractText").text = span
    fake._responses.extend([_FakeResponse(200, content=json.dumps(raw).encode()),
                            _FakeResponse(200, content=json.dumps(_esummary("222")).encode()),
                            _FakeResponse(200, content=ET.tostring(xml))])
    new = execute_to_researcher_review(**args, successor_authorization_sha256=ref["sha256"])
    assert new["status"] == "RESEARCHER_FINAL_DECISION_REQUIRED"
    assert new["report_markdown"].strip() and not new["research_task_completed"]
    assert new["final_review"]["packet"]["workflow_id"] != old["final_review"]["packet"]["workflow_id"]
    assert execute_to_researcher_review(**args, successor_authorization_sha256=ref["sha256"]) == new
    assert len(fake.calls) == 6 and len(sdk.calls) == 6 and len(reviewer.calls) == 1
