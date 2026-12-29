"""Versioned native subscription receipts, kept separate from API responses."""
import json
from datetime import datetime

from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.providers.codex_subscription import (
    SCHEMA_PROJECTION,
    TRANSPORT,
    parse_events,
    subscription_wire_schema,
)
from pca_research_agent.providers.openai_responses import (
    ProviderCallBundle,
    ProviderCallReceipt,
    ProviderCallStore,
    ProviderCallStoreError,
    _artifact_reference,
    _canonical_json_bytes,
    _read_private_json,
    _validate_component,
)
from pca_research_agent.providers.scientific_contracts import (
    SCIENTIFIC_CONTRACTS,
    scientific_candidate_schema,
    scientific_instructions,
)
from pca_research_agent.review.prompts import (
    AUTHORIZED_REVIEW_SYSTEM_RULES,
    AUTHORIZED_REVIEW_VERSION,
    SCIENTIFIC_REVIEW_SYSTEM_RULES,
    SCOPED_REVIEW_SYSTEM_RULES,
    SCOPED_REVIEW_VERSION,
    scientific_review_provider_input_payload,
)


def subscription_schema(operation, schema_root):
    filename = {"pubmed_relevance_blind_review": "relevance_blind_scientific_assessment.schema.json",
                "pubmed_query_plan": "pubmed_query_plan_host.schema.json"}.get(operation, SCIENTIFIC_CONTRACTS[operation][0])
    return json.loads((schema_root / filename).read_text())


def subscription_contract(operation, schema_root, *, prompt_version=None, input_payload=None):
    if operation == "literature_scope_review":
        from pca_research_agent.review.literature_scope import literature_scope_review_request

        if prompt_version not in {None, "literature_scope_review.v1"} or not isinstance(input_payload, dict):
            raise ValueError("Scoped literature review requires its exact input contract")
        target = input_payload["target"]
        expected = literature_scope_review_request(target["original_graph"], target["delivery_scope"],
                                                   task_boundary=target["task_boundary"])
        binding = input_payload.get("confirmation_binding")
        if (not isinstance(binding, dict) or set(binding) != {"task_id", "packet_sha256", "researcher_id", "decision"}
                or binding["decision"] != "CONFIRM_TASK_BOUNDARY"
                or any(not isinstance(binding[k], str) or not binding[k].strip() for k in binding)
                or len(binding["packet_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in binding["packet_sha256"])):
            raise ValueError("Scoped review confirmation binding is invalid")
        expected["confirmation_binding"] = binding
        if input_payload != expected:
            raise ValueError("Scoped review input differs from its native contract")
        return expected["output_schema"], expected["prompt_version"], " ".join(expected["system_rules"])
    if operation == "requested_action_classification":
        from pca_research_agent.dispatcher.requested_action import (
            ACTION_CONTRACT_VERSION,
            ACTION_RULES,
            action_output_schema,
        )

        if prompt_version not in {None, ACTION_CONTRACT_VERSION}:
            raise ValueError("Unsupported requested-action prompt version")
        return action_output_schema(), ACTION_CONTRACT_VERSION, ACTION_RULES
    if operation in {"research_intent_extraction", "question_graph_composition"}:
        from pca_research_agent.decomposition.strict_composition import (
            LEGACY_STRICT_INTENT_RULES,
            STRICT_COMPOSITION_RULES,
            STRICT_COMPOSITION_VERSION,
            STRICT_INTENT_RULES,
            STRICT_INTENT_V2_RULES,
            STRICT_INTENT_VERSION,
            strict_intent_candidate_schema,
        )

        schema_name, prompt, instructions = {
            "research_intent_extraction": (
                "research_intent_candidate.schema.json", STRICT_INTENT_VERSION, STRICT_INTENT_RULES),
            "question_graph_composition": (
                "question_graph_candidate.schema.json", STRICT_COMPOSITION_VERSION, STRICT_COMPOSITION_RULES),
        }[operation]
        schema = json.loads((schema_root / schema_name).read_text())
        if operation == "research_intent_extraction":
            if prompt_version == "research_intent_strict_v1":
                prompt, instructions = prompt_version, LEGACY_STRICT_INTENT_RULES
            elif prompt_version == "research_intent_strict_v2":
                prompt, instructions = prompt_version, STRICT_INTENT_V2_RULES
                schema = strict_intent_candidate_schema(schema)
            elif prompt_version in {None, STRICT_INTENT_VERSION}:
                schema = strict_intent_candidate_schema(schema)
            else:
                raise ValueError("Unsupported strict intent prompt version")
    elif operation == "scientific_review":
        schema_name, prompt, instructions = (
            "scientific_review_candidate.schema.json", "scientific_review.v2",
            SCIENTIFIC_REVIEW_SYSTEM_RULES,
        )
        schema = json.loads((schema_root / schema_name).read_text())
        if prompt_version == AUTHORIZED_REVIEW_VERSION:
            prompt, instructions = AUTHORIZED_REVIEW_VERSION, AUTHORIZED_REVIEW_SYSTEM_RULES
        elif prompt_version == SCOPED_REVIEW_VERSION:
            prompt, instructions = SCOPED_REVIEW_VERSION, SCOPED_REVIEW_SYSTEM_RULES
        elif prompt_version not in {None, "scientific_review.v2"}:
            raise ValueError("Unsupported scientific review prompt version")
    else:
        schema_name, prompt = SCIENTIFIC_CONTRACTS[operation]
        schema = scientific_candidate_schema(subscription_schema(operation, schema_root))
        instructions = scientific_instructions(operation)
        if operation == "pubmed_relevance_blind_review":
            if prompt_version in {None, "pubmed_relevance_blind_review_v2"}:
                prompt = "pubmed_relevance_blind_review_v2"
                instructions += (
                    " Output field rules override the generic evidence_spans example in the input."
                    " For DECIDED/RELEVANT provide 1-3 verbatim abstract spans."
                    " For DECIDED/NOT_RELEVANT or DECIDED/INSUFFICIENT_ABSTRACT,"
                    " evidence_spans MUST be []; put the exclusion explanation in rationale."
                    " For UNRESOLVED_BLOCK, decision MUST be null and evidence_spans MUST be []."
                    " DECIDED requires a non-null decision. Preserve every supplied PMID."
                )
            elif prompt_version != "pubmed_relevance_blind_review_v1":
                raise ValueError("Unsupported blind relevance prompt version")
    return schema, prompt, instructions


class SubscriptionCallStore(ProviderCallStore):
    """Reuse immutable private bundle storage, not API wire validation."""
    def _bundle_path(self, task_id, call_id):
        _validate_component(task_id, "task_id")
        _validate_component(call_id, "call_id")
        target = self._runs_root
        for name in (task_id, "provider_calls", call_id):
            target = target / name
            if target.is_symlink():
                raise ProviderCallStoreError("Subscription path contains a symlink")
        return target

    def _validate_receipt(self, payload):
        schema = json.loads((self._schema_root / "subscription_call_receipt.schema.json").read_text())
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
        if (not payload["call_id"].startswith("provider_call_subscription_")
                or payload["status"] != "SUCCESS" or payload["error"] is not None
                or payload["request_id"] is not None):
            raise ProviderCallStoreError("Unsupported subscription receipt")

    def load(self, *, task_id, call_id):
        target = self._bundle_path(task_id, call_id)
        if target.is_symlink() or {p.name for p in target.iterdir()} != {"request.json", "response.json", "receipt.json"}:
            raise ProviderCallStoreError("Invalid subscription bundle directory")
        request, request_bytes = _read_private_json(target / "request.json")
        outcome, outcome_bytes = _read_private_json(target / "response.json")
        receipt, receipt_bytes = _read_private_json(target / "receipt.json")
        self._validate_receipt(receipt)
        for value, raw in ((request, request_bytes), (outcome, outcome_bytes), (receipt, receipt_bytes)):
            if raw != _canonical_json_bytes(value):
                raise ProviderCallStoreError("Noncanonical subscription artifact")
        for value in (request, outcome, receipt):
            if value.get("schema_version") != "2.0.0" or value.get("call_id") != call_id:
                raise ProviderCallStoreError("Subscription identity mismatch")
        if receipt["task_id"] != task_id or request.get("task_id") != task_id:
            raise ProviderCallStoreError("Subscription task mismatch")
        for key, name, kind, raw in (
            ("request_artifact", "request.json", "provider_request", request_bytes),
            ("outcome_artifact", "response.json", "provider_response", outcome_bytes),
        ):
            if receipt[key] != _artifact_reference(kind, (target / name).relative_to(self._runs_root).as_posix(), raw):
                raise ProviderCallStoreError("Subscription artifact hash mismatch")
        body = request.get("request_body", {})
        schema, prompt, instructions = subscription_contract(
            receipt["operation"], self._schema_root, prompt_version=receipt["prompt_version"],
            input_payload=request.get("input_payload"))
        if (request.get("transport") != TRANSPORT or request.get("provider") != "OpenAI"
                or request.get("operation") != receipt["operation"]
                or request.get("started_at_utc") != receipt["started_at_utc"]
                or request.get("prompt_version") != prompt or receipt["prompt_version"] != prompt
                or set(body) != {"model", "reasoning", "max_output_tokens", "output_schema", "instructions"}
                or body["model"] != receipt["model_requested"]
                or body["reasoning"] != {"effort": receipt["reasoning_effort"]}
                or type(body["max_output_tokens"]) is not int or not 256 <= body["max_output_tokens"] <= 128000
                or body["output_schema"] != schema or body["instructions"] != instructions):
            raise ProviderCallStoreError("Subscription request contract mismatch")
        if receipt["operation"] == "scientific_review":
            projected = request["input_payload"]
            context = projected.get("confirmed_delivery_context")
            expected_context_version = {SCOPED_REVIEW_VERSION: "1.0.0",
                                        AUTHORIZED_REVIEW_VERSION: "1.1.0"}.get(prompt)
            if ((expected_context_version is None and context is not None)
                    or (expected_context_version is not None and
                        (not isinstance(context, dict) or context.get("schema_version") != expected_context_version))
                    or projected != scientific_review_provider_input_payload(
                        projected["research_question_graph"], confirmed_delivery_context=context)):
                raise ProviderCallStoreError("Subscription review input differs from its prompt contract")
        observation = parse_events(outcome["raw_jsonl"].encode(), exit_code=outcome["exit_code"])
        # Older v2 fixtures predate projection metadata. When supplied, both
        # fields must bind exactly to the unchanged full local request schema.
        if (("wire_schema" in outcome or "wire_schema_projection" in outcome)
                and (outcome.get("wire_schema_projection") not in {"SUBSCRIPTION_SCHEMA_SUBSET_V1", SCHEMA_PROJECTION}
                     or outcome.get("wire_schema") != subscription_wire_schema(
                         schema, version=outcome["wire_schema_projection"]))):
            raise ProviderCallStoreError("Subscription wire schema differs from local contract projection")
        if (observation != outcome["observation"] or observation["thread_id"] != receipt["response_id"]
                or observation["usage"] != receipt["usage"]
                or json.loads(observation["output_text"]) != outcome["parsed_output"]
                or datetime.fromisoformat(receipt["completed_at_utc"]) < datetime.fromisoformat(receipt["started_at_utc"])):
            raise ProviderCallStoreError("Subscription raw evidence mismatch")
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(outcome["parsed_output"])
        ref = _artifact_reference("provider_call_receipt", (target / "receipt.json").relative_to(self._runs_root).as_posix(), receipt_bytes)
        ref["media_type"] = "application/json"
        return ProviderCallBundle(ProviderCallReceipt(**receipt), request, outcome, ref)


def source_output(bundle):
    if bundle.receipt.schema_version == "2.0.0":
        return json.loads(parse_events(bundle.outcome["raw_jsonl"].encode(), exit_code=bundle.outcome["exit_code"])["output_text"])
    from pca_research_agent.providers.scientific_receipts import raw_structured_output

    return raw_structured_output(bundle.outcome["sdk_response"])


def source_model(bundle):
    if bundle.receipt.schema_version == "2.0.0":
        # Host-selected model, explicitly not server attested (raw observation).
        if bundle.request.get("transport") != TRANSPORT or bundle.receipt.model_returned is not None:
            raise ValueError("Invalid host identity evidence")
        return bundle.receipt.model_requested
    if bundle.receipt.model_requested != bundle.receipt.model_returned:
        raise ValueError("API model identity mismatch")
    return bundle.receipt.model_returned
