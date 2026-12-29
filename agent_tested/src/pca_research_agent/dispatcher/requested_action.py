"""Opt-in semantic action contract. Routing is never execution authorization."""
from hashlib import sha256

ACTION_CONTRACT_VERSION = "requested_action.v1"
ACTION_KINDS = {
    "LITERATURE": "EXPERT_KNOWLEDGE",
    "ANALYSIS": "ANALYSIS_TASK",
    "MIXED": "END_TO_END_RESEARCH",
    "UNRESOLVED": "AMBIGUOUS",
}


def action_output_schema():
    return {"type": "object", "additionalProperties": False,
            "required": ["contract_version", "input_sha256", "requested_action",
                         "evidence_spans", "confidence", "rationale"],
            "properties": {
                "contract_version": {"const": ACTION_CONTRACT_VERSION},
                "input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                "requested_action": {"enum": list(ACTION_KINDS)},
                "evidence_spans": {"type": "array", "minItems": 1,
                                   "items": {"type": "string", "minLength": 1}},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "rationale": {"type": "array", "items": {"type": "string"}},
            }}


ACTION_RULES = """
Identify the action the researcher requests, not the topic of the papers.
LITERATURE: find, compare or extract already reported evidence, including reported
Cox models, adjusted estimates, single-cell studies or named public datasets.
ANALYSIS: perform new computation on data, fit models, download/process matrices,
or create new analytical results. Mentioning a method or dataset alone is insufficient.
MIXED: explicitly requests both literature work and new data analysis; preserve both.
UNRESOLVED: the action is ambiguous; do not silently choose a cheaper or available route.
Respect negation and scope restrictions. 'Do not fit models' is not a request to fit.
Return exact excerpts establishing the requested action and any exclusions. For an
ambiguous request quote its ambiguous wording. Do not answer the biomedical question.
Echo input_sha256 and contract_version exactly. Confidence is not authorization.
""".strip()


def action_request(raw_text):
    return {
        "contract_version": ACTION_CONTRACT_VERSION,
        "input_sha256": sha256(raw_text.encode()).hexdigest(),
        "system_rules": ACTION_RULES,
        "output_contract": {
            "contract_version": ACTION_CONTRACT_VERSION,
            "input_sha256": "copy input_sha256",
            "requested_action": list(ACTION_KINDS),
            "evidence_spans": ["literal nonempty excerpts from raw_text"],
            "confidence": "number from 0 to 1",
            "rationale": ["explain requested action and restrictions"],
        },
    }


def action_dispatch_request(request, normalized_text):
    return {"raw_text": request.raw_text, "normalized_text": normalized_text,
            "input_mode": request.input_mode.value, "context": request.context.value,
            "default_disease_context": "prostate cancer", **action_request(request.raw_text)}


def validate_action(payload, raw_text):
    """Check binding and vocabulary, not semantic correctness of the model's choice."""
    expected = action_request(raw_text)
    if any(payload.get(key) != expected[key] for key in ("contract_version", "input_sha256")):
        raise ValueError("Requested-action contract_version and input_sha256 must match the values returned in the requested_action_contract")
    action = payload.get("requested_action")
    if not isinstance(action, str) or action not in ACTION_KINDS:
        raise ValueError(f"requested_action must be one of: {sorted(ACTION_KINDS)}")
    spans = payload.get("evidence_spans")
    if not isinstance(spans, list) or not spans or any(
        not isinstance(span, str) or not span.strip() or span not in raw_text for span in spans
    ):
        raise ValueError("evidence_spans must be a nonempty list of nonempty strings copied verbatim from raw_text")
    kind = ACTION_KINDS[action]
    if "request_kind" in payload and payload["request_kind"] != kind:
        raise ValueError(f"request_kind must be {kind} for the selected requested_action")
    return kind
