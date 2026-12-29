"""Content-addressed provenance for one authorized replan successor."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema


class ReplanAuthorizationError(RuntimeError):
    """Raised when successor authorization provenance cannot be trusted."""


_ARTIFACT_TYPES = {
    "source_plan_artifact": "research_plan_graph",
    "candidate_artifact": "replan_candidate",
    "candidate_artifact_index_artifact": "replan_candidate_artifact_index",
    "review_packet_artifact": "replan_review_packet",
    "review_artifact": "replan_review",
    "review_artifact_index_artifact": "replan_review_artifact_index",
    "decision_artifact": "replan_researcher_decision",
    "decision_artifact_index_artifact": (
        "replan_researcher_decision_artifact_index"
    ),
}


def build_replan_authorization_record(
    *,
    task_id: str,
    source_plan_id: str,
    source_plan_version: int,
    source_plan_sha256: str,
    source_plan_artifact: Mapping[str, Any],
    source_last_event_id: str | None,
    source_work_node_id: str | None,
    replan_trigger: str,
    replan_reason: str,
    replan_candidate_id: str,
    replan_review_id: str,
    replan_researcher_decision_id: str,
    candidate_artifact: Mapping[str, Any],
    candidate_artifact_index_artifact: Mapping[str, Any],
    review_packet_artifact: Mapping[str, Any],
    review_artifact: Mapping[str, Any],
    review_artifact_index_artifact: Mapping[str, Any],
    decision_artifact: Mapping[str, Any],
    decision_artifact_index_artifact: Mapping[str, Any],
    authorized_candidate_plan_id: str,
    authorized_candidate_plan_sha256: str,
    approved_experimental_capabilities: Sequence[str],
    researcher_id: str,
    authorization_source: str = "CODEX_HOST",
) -> dict[str, Any]:
    """Build one immutable authorization record from already verified sources."""

    base: dict[str, Any] = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "source_plan_id": source_plan_id,
        "source_plan_version": source_plan_version,
        "source_plan_sha256": source_plan_sha256,
        "source_plan_artifact": dict(source_plan_artifact),
        "source_last_event_id": source_last_event_id,
        "source_work_node_id": source_work_node_id,
        "replan_trigger": replan_trigger,
        "replan_reason": replan_reason,
        "replan_candidate_id": replan_candidate_id,
        "replan_review_id": replan_review_id,
        "replan_researcher_decision_id": replan_researcher_decision_id,
        "candidate_artifact": dict(candidate_artifact),
        "candidate_artifact_index_artifact": dict(
            candidate_artifact_index_artifact
        ),
        "review_packet_artifact": dict(review_packet_artifact),
        "review_artifact": dict(review_artifact),
        "review_artifact_index_artifact": dict(
            review_artifact_index_artifact
        ),
        "decision_artifact": dict(decision_artifact),
        "decision_artifact_index_artifact": dict(
            decision_artifact_index_artifact
        ),
        "authorized_candidate_plan_id": authorized_candidate_plan_id,
        "authorized_candidate_plan_sha256": authorized_candidate_plan_sha256,
        "approved_experimental_capabilities": list(
            approved_experimental_capabilities
        ),
        "researcher_id": researcher_id,
        "authorization_source": authorization_source,
    }
    record = {
        "replan_authorization_id": _authorization_id(base),
        **base,
    }
    return validate_replan_authorization_record(record)


def validate_replan_authorization_record(
    value: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate schema, canonical identity, and exact Artifact roles."""

    record = _json_value(dict(value))
    schema_path = (
        resource_root()
        / "schemas"
        / "replan_authorization.schema.json"
    )
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(record)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ReplanAuthorizationError(
            "Replan authorization does not match its declared schema"
        ) from error
    approvals = record["approved_experimental_capabilities"]
    if approvals != sorted(set(approvals)):
        raise ReplanAuthorizationError(
            "Approved experimental Capabilities must be sorted and unique"
        )
    for field, artifact_type in _ARTIFACT_TYPES.items():
        if record[field]["artifact_type"] != artifact_type:
            raise ReplanAuthorizationError(
                f"Replan authorization Artifact has the wrong role: {field}"
            )
    if record["source_plan_artifact"]["sha256"] != record["source_plan_sha256"]:
        raise ReplanAuthorizationError(
            "Source plan Artifact hash differs from the authorized source hash"
        )
    expected_id = _authorization_id(
        {
            key: item
            for key, item in record.items()
            if key != "replan_authorization_id"
        }
    )
    if record["replan_authorization_id"] != expected_id:
        raise ReplanAuthorizationError(
            "Replan authorization content differs from its immutable ID"
        )
    return record


def _authorization_id(payload: Mapping[str, Any]) -> str:
    content = json.dumps(
        _json_value(dict(payload)),
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"replan_authorization_{hashlib.sha256(content).hexdigest()[:20]}"


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ReplanAuthorizationError(
                "Replan authorization JSON object keys must be strings"
            )
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value
