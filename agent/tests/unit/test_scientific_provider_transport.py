"""Offline SDK doubles and native scientific workflows; not live evidence."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.evidence.claim_direction import PubMedClaimDirectionWorkflow
from pca_research_agent.evidence.explicit_claim import PubMedExplicitClaimBindingWorkflow
from pca_research_agent.evidence.relevance import (
    relevance_blind_review_model_request,
    relevance_proposal_model_request,
)
from pca_research_agent.evidence.relevance_blind_assessment import (
    RelevanceBlindScientificAssessment,
    validate_blind_assessment,
)
from pca_research_agent.providers.openai_responses import (
    OpenAIProviderCallError,
    OpenAIScientificWorkflowClient,
    ProviderCallStore,
    _openai_schema_subset,
)
from pca_research_agent.providers.scientific_contracts import (
    RUNTIME_FIELDS,
    SCIENTIFIC_CONTRACTS,
    scientific_candidate_schema,
)
from pca_research_agent.providers.scientific_receipts import materialize_scientific_output
from pca_research_agent.runtime.model_budget import TaskModelEnvelope
from tests.unit.test_claim_direction_screening import (
    _approved_relevance,
)
from tests.unit.test_claim_direction_screening import (
    _proposal as direction_proposal,
)
from tests.unit.test_claim_direction_screening import (
    _review as direction_review,
)
from tests.unit.test_explicit_claim_binding import _proposal as explicit_proposal
from tests.unit.test_explicit_claim_binding import _review as explicit_review
from tests.unit.test_provider_budget_bridge import Response, Usage
from tests.unit.test_relevance_blind_assessment import _assessment_payload, _proposal, _snapshot

TASK = "scientific-transport-pilot"


@pytest.mark.parametrize("operation", SCIENTIFIC_CONTRACTS)
def test_scientific_wire_schemas_use_supported_structured_output_subset(operation):
    root = Path(__file__).resolve().parents[2]
    filename, _ = SCIENTIFIC_CONTRACTS[operation]
    local = json.loads((root / "schemas" / filename).read_text())
    wire = _openai_schema_subset(scientific_candidate_schema(local))

    def inspect(schema):
        assert not ({"oneOf", "allOf", "not", "if", "then", "else",
                     "dependentRequired", "dependentSchemas"} & schema.keys())
        if "properties" in schema:
            assert schema["additionalProperties"] is False
            assert set(schema["required"]) == set(schema["properties"])
            for value in schema["properties"].values():
                inspect(value)
        for value in schema.get("$defs", {}).values():
            inspect(value)
        if "items" in schema:
            inspect(schema["items"])
        for value in schema.get("anyOf", []):
            inspect(value)

    assert wire["type"] == "object" and "anyOf" not in wire
    inspect(wire)


def test_wire_nullable_decision_does_not_weaken_local_scientific_gate(tmp_path):
    h = Harness(tmp_path)
    snapshot = _snapshot()
    candidate = _assessment_payload(snapshot)
    candidate["records"][0]["status"] = "DECIDED"
    candidate["records"][0]["decision"] = None
    with pytest.raises(OpenAIProviderCallError):
        h.run("pubmed_relevance_blind_review", relevance_blind_review_model_request(snapshot),
              candidate)
    assert len(h.calls) == 1


class Harness:
    def __init__(self, root):
        self.root = root
        self.store = TaskBudgetControlStore(root)
        self.store.start_session(task_id=TASK, raw_request="Synthetic transport test")
        self.store.bind_envelope(TASK, TaskModelEnvelope(
            task_id=TASK, boundary_sha256="a" * 64, pricing_sha256="b" * 64,
            model="gpt-5.6-sol", stages=tuple(SCIENTIFIC_CONTRACTS), cost_ceiling_usd=1,
            input_price_per_million=1, output_price_per_million=2,
        ))
        self.calls = []

    def run(self, operation, request, output, *, proposal=None, inject=None, raw_override=None):
        candidate = {key: value for key, value in output.items() if key not in RUNTIME_FIELDS}
        if operation == "pubmed_relevance_blind_review":
            candidate["schema_version"] = "1.1.0"
        candidate.update(inject or {})
        response = Response()
        response.id = "resp_" + operation
        response.output_text = json.dumps(candidate)
        response.usage = Usage(response)
        if raw_override is not None:
            original = response.to_dict
            response.to_dict = lambda: {**original(), "output_text": json.dumps(raw_override)}
        harness = self

        class Client:
            max_retries = 0

            def __init__(self):
                self.responses = self

            def create(self, **body):
                assert TaskBudgetControlStore(harness.root).budget(TASK).pending is not None
                harness.calls.append(body)
                return response

        call_id = "provider_call_" + operation
        client = OpenAIScientificWorkflowClient(
            task_id=TASK, runs_root=self.root, client=Client(), call_id_factory=lambda: call_id,
            before_call=lambda req: self.store.reserve_call(
                TASK, req, input_token_ceiling=1000,
                work_unit_id=request["task_context"]["workflow_id"],
            ),
        )
        client.execute_scientific_request(operation, request)
        self.store.settle_call(TASK, call_id)
        return materialize_scientific_output(
            ProviderCallStore(self.root), task_id=TASK, call_id=call_id,
            proposal_call_id="provider_call_" + proposal if proposal else None,
        )


def test_native_blind_relevance_calls_have_runtime_owned_provenance(tmp_path):
    h = Harness(tmp_path)
    snapshot = _snapshot()
    proposal = h.run("pubmed_relevance_proposal", relevance_proposal_model_request(snapshot),
                     _proposal(snapshot).to_dict())
    result = h.run("pubmed_relevance_blind_review", relevance_blind_review_model_request(snapshot),
                   _assessment_payload(snapshot), proposal="pubmed_relevance_proposal")
    assert result.payload["model_provenance"]["provider"] == "OpenAI"
    assert result.payload["model_provenance"]["mode"] == "PROVIDER_API"
    assert result.payload["independent_review"] is True
    validate_blind_assessment(
        snapshot=snapshot, assessment=RelevanceBlindScientificAssessment.from_dict(result.payload),
    )
    assert result.proposal_receipt_artifact == proposal.receipt_artifact
    assert result.independence_assurance == "DISTINCT_STATELESS_PROVIDER_CALL_EXACT_SOURCE_BINDING"
    assert len(h.calls) == 2
    for body in h.calls:
        assert not (RUNTIME_FIELDS & body["text"]["format"]["schema"]["properties"].keys())
    with pytest.raises(ValueError, match="distinct exact proposal"):
        materialize_scientific_output(ProviderCallStore(tmp_path), task_id=TASK,
                                     call_id="provider_call_pubmed_relevance_blind_review")


def test_explicit_and_direction_adapters_feed_native_validators(tmp_path):
    h = Harness(tmp_path)
    source = _approved_relevance(tmp_path, task_id=TASK)
    binding = PubMedExplicitClaimBindingWorkflow(runs_root=tmp_path)
    prepared = binding.prepare(task_id=TASK, relevance_workflow_id=source[0], relevance_screening_id=source[1])
    workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
    proposed = h.run("explicit_claim_proposal", prepared["model_request"], explicit_proposal(workflow_id))
    review_input = binding.submit_proposal(task_id=TASK, workflow_id=workflow_id,
                                           explicit_claim_proposal=proposed.payload)
    reviewed = h.run("explicit_claim_review", review_input["model_request"], explicit_review(workflow_id),
                     proposal="explicit_claim_proposal")
    manifest = binding.finalize_review(task_id=TASK, workflow_id=workflow_id,
                                       explicit_claim_review=reviewed.payload)["explicit_claim_binding_manifest"]
    direction = PubMedClaimDirectionWorkflow(runs_root=tmp_path)
    prepared = direction.prepare(task_id=TASK, claim_binding_workflow_id=workflow_id,
                                 claim_binding_id=manifest["claim_binding_id"], claim_id=manifest["claims"][0]["claim_id"])
    context = prepared["model_request"]["task_context"]
    wid, cid = context["workflow_id"], context["claim_id"]
    proposed = h.run("pubmed_claim_direction_proposal", prepared["model_request"], direction_proposal(wid, cid))
    review_input = direction.submit_proposal(task_id=TASK, workflow_id=wid, claim_direction_proposal=proposed.payload)
    reviewed = h.run("pubmed_claim_direction_review", review_input["model_request"], direction_review(wid, cid),
                     proposal="pubmed_claim_direction_proposal")
    result = direction.finalize_review(task_id=TASK, workflow_id=wid, scientific_review=reviewed.payload)
    assert result["status"] == "APPROVED"
    assert result["claim_direction_manifest"]["can_enter_claim_ledger"] is False
    assert len(h.calls) == 4


@pytest.mark.parametrize("field", ["model_provenance", "independent_review"])
def test_model_cannot_write_its_own_provenance(tmp_path, field):
    h = Harness(tmp_path)
    snapshot = _snapshot()
    with pytest.raises(OpenAIProviderCallError):
        h.run("pubmed_relevance_proposal", relevance_proposal_model_request(snapshot),
              _proposal(snapshot).to_dict(), inject={field: {"provider": "invented"}})
    assert h.store.budget(TASK).pending is not None


def test_blind_request_rejects_added_prior_assessment_before_call(tmp_path):
    h = Harness(tmp_path)
    snapshot = _snapshot()
    request = deepcopy(relevance_blind_review_model_request(snapshot))
    request["candidate_assessment"] = _proposal(snapshot).to_dict()
    with pytest.raises(ValueError, match="must not receive"):
        h.run("pubmed_relevance_blind_review", request, _assessment_payload(snapshot))
    assert h.calls == [] and h.store.budget(TASK).pending is None


def test_blind_review_cannot_change_the_question_between_calls(tmp_path):
    h = Harness(tmp_path)
    snapshot = _snapshot()
    h.run("pubmed_relevance_proposal", relevance_proposal_model_request(snapshot), _proposal(snapshot).to_dict())
    request = relevance_blind_review_model_request(snapshot)
    request["task_context"]["research_question"] = "A substituted question"
    with pytest.raises(ValueError, match="exact proposal source context"):
        h.run("pubmed_relevance_blind_review", request, _assessment_payload(snapshot),
              proposal="pubmed_relevance_proposal")


def test_raw_output_must_match_the_parsed_artifact(tmp_path):
    h = Harness(tmp_path)
    snapshot = _snapshot()
    with pytest.raises(ValueError, match="differs from raw response"):
        h.run("pubmed_relevance_proposal", relevance_proposal_model_request(snapshot),
              _proposal(snapshot).to_dict(), raw_override={"different": "payload"})


def test_response_cannot_target_another_workflow(tmp_path):
    h = Harness(tmp_path)
    snapshot = _snapshot()
    with pytest.raises(ValueError, match="another workflow"):
        h.run("pubmed_relevance_proposal", relevance_proposal_model_request(snapshot),
              _proposal(snapshot).to_dict(), inject={"workflow_id": "relevance_ffffffffffffffff"})
