"""Deterministic cross-object validation for E2p ResearchTask reports.

This pure validator does not establish packet authority or independent-review
provenance. Production callers must first load a full-content-verified writing
packet from the immutable Store, and ``validate_approved_final`` must only be called
after the separate review workflow has approved the exact proposal.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochError,
    _canonical_json_bytes,
    _json_object,
)
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputError,
    _validate_packet_identity,
)

_CHECK_IDS = (
    "REPORT_AND_PACKET_SCHEMA_VALID",
    "PACKET_IDENTITY_AND_REPORT_BINDING_EXACT",
    "REPORT_ID_RECALCULATED",
    "BODY_SECTION_UNIT_BIJECTION_VALID",
    "SPECIAL_SECTION_SUBGATES_COHERENT",
    "SOURCE_IDS_SCOPE_AUTHORIZED",
    "CLAIM_RECORD_SCOPE_EXACT",
    "CLAIM_STRENGTH_NOT_UPGRADED",
    "SYNTHESIS_USES_ADMITTED_INFERENCE",
    "DELIVERY_PROOF_USE_RESTRICTED",
    "NUMERIC_TRACE_COMPLETE",
    "CITATION_TRACE_COMPLETE",
    "NON_NARRATIVE_DISPLAY_TEXT_CONTROLLED",
    "PERMISSIONS_REMAIN_CLOSED",
)
_SPECIAL_SECTIONS = (
    ("abstract", "ABSTRACT"),
    ("discussion", "DISCUSSION"),
    ("conclusion", "CONCLUSION"),
)
_NUMERIC_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:(?:[eE][+\-−]?\d+)|(?:\s*[×x]\s*10\s*\^?\s*[+\-−]?\d+))?"
    r"(?:\s*[%‰‱٪])?"
    r"(?![0-9_])"
)
_RATE_SUFFIXES = ("%", "‰", "‱", "٪")
_CITATION_MARKER = re.compile(r"\[@[A-Z]+\]")
_CITATION_LIKE = re.compile(
    r"\[@[^\]\r\n]+\]"
    r"|\[(?:\d+(?:\s*[-,;]\s*\d+)*)\]"
    r"|\([A-Z][A-Za-z'’\-]+(?:\s+et\s+al\.)?,\s*(?:19|20)\d{2}[a-z]?\)"
)
_CONTROLLED_TITLE = "Source-bound ResearchTask report"


class ResearchTaskReportSemanticError(RuntimeError):
    """Raised when a proposed E2p report exceeds its frozen source packet."""


class ResearchTaskReportSemanticValidator:
    """Validate report structure, source scope, strength, and exact traces."""

    def __init__(self, schema_root: Path | None = None) -> None:
        self._schema_root = schema_root or resource_root() / "schemas"

    def validate_proposal(
        self,
        *,
        report: Mapping[str, Any],
        packet: Mapping[str, Any],
    ) -> dict[str, Any]:
        return self._validate(report=report, packet=packet, mode="PROPOSAL")

    def validate_approved_final(
        self,
        *,
        report: Mapping[str, Any],
        packet: Mapping[str, Any],
    ) -> dict[str, Any]:
        return self._validate(report=report, packet=packet, mode="APPROVED_FINAL")

    def _validate(
        self,
        *,
        report: Mapping[str, Any],
        packet: Mapping[str, Any],
        mode: str,
    ) -> dict[str, Any]:
        report_object = _strict_object(report, label="report")
        packet_object = _strict_object(packet, label="writing packet")
        self._validate_schema(
            report_object,
            "research_task_report.schema.json",
        )
        self._validate_schema(
            packet_object,
            "research_task_report_writing_packet.schema.json",
        )
        try:
            _validate_packet_identity(packet_object)
        except ResearchTaskReportWritingInputError as error:
            raise ResearchTaskReportSemanticError(
                "E2p semantic validation requires an identity-valid writing packet"
            ) from error

        _validate_report_binding(report_object, packet_object)
        _validate_report_id(report_object)
        body_units, special_units = _validate_section_bijection(
            report_object,
            mode=mode,
        )
        _validate_controlled_display_text(report_object)
        catalogs = _catalogs(packet_object)
        for unit in (*body_units, *special_units):
            _validate_narrative_unit(
                unit,
                catalogs=catalogs,
            )
        _validate_closed_permissions(report_object)

        checks = [{"check_id": item, "status": "PASS"} for item in _CHECK_IDS]
        packet_sha256 = hashlib.sha256(
            _canonical_json_bytes(packet_object)
        ).hexdigest()
        check = {
            "schema_version": "1.0.0",
            "semantic_check_id": _semantic_check_id(
                report=report_object,
                packet=packet_object,
                packet_sha256=packet_sha256,
                mode=mode,
                checks=checks,
            ),
            "task_id": report_object["task_id"],
            "report_writing_packet_id": packet_object["report_writing_packet_id"],
            "report_writing_packet_sha256": packet_sha256,
            "report_id": report_object["report_id"],
            "validation_mode": mode,
            "checks": checks,
            "status": "PASS",
        }
        self._validate_schema(check, "research_task_report_semantic_check.schema.json")
        return check

    def _validate_schema(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads(
                (self._schema_root / schema_name).read_text(encoding="utf-8")
            )
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise ResearchTaskReportSemanticError(
                f"E2p semantic validation failed {schema_name}"
            ) from error


def research_task_report_id(report: Mapping[str, Any]) -> str:
    """Return the deterministic ID for a complete report object."""

    payload = _strict_object(report, label="report identity payload")
    payload.pop("report_id", None)
    digest = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()[:16]
    return f"research_task_report_{digest}"


def _strict_object(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    try:
        return _json_object(value)
    except (ExecutionCoverageEpochError, TypeError, ValueError) as error:
        raise ResearchTaskReportSemanticError(f"E2p {label} is not strict JSON") from error


def _validate_report_binding(
    report: Mapping[str, Any],
    packet: Mapping[str, Any],
) -> None:
    exact = {
        "task_id": "task_id",
        "source_report_writing_packet_id": "report_writing_packet_id",
        "source_coverage_matrix_id": "coverage_matrix_id",
        "source_coverage_epoch_id": "coverage_epoch_id",
        "source_delivery_scope_contract_id": "delivery_scope_contract_id",
        "body_status": "writing_mode",
        "coverage_gaps": "coverage_gaps",
        "required_coverage_gaps": "required_coverage_gaps",
        "writing_mode_reason_codes": "writing_mode_reason_codes",
        "e2m_source_status": "e2m_source_status",
    }
    for report_field, packet_field in exact.items():
        if report[report_field] != packet[packet_field]:
            raise ResearchTaskReportSemanticError(
                f"E2p report field {report_field} differs from its writing packet"
            )
    if report["section_order"] != packet["writing_policy"]["required_body_sections"]:
        raise ResearchTaskReportSemanticError("E2p report section order changed")
    if _parse_utc(str(report["generated_at_utc"])) < _parse_utc(
        str(packet["captured_at_utc"])
    ):
        raise ResearchTaskReportSemanticError(
            "E2p report generation time precedes its writing packet"
        )


def _validate_report_id(report: Mapping[str, Any]) -> None:
    if report["report_id"] != research_task_report_id(report):
        raise ResearchTaskReportSemanticError(
            "E2p report ID differs from canonical report content"
        )


def _validate_section_bijection(
    report: Mapping[str, Any],
    *,
    mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    expected_review = "PENDING_INDEPENDENT_REVIEW" if mode == "PROPOSAL" else "APPROVED"
    body_units = [dict(item) for item in report["narrative_units"]]
    body_by_id = _unique_catalog(
        body_units,
        "narrative_unit_id",
        "body narrative unit",
        require_sorted=False,
    )
    flattened: list[str] = []
    for position, section_id in enumerate(report["section_order"], start=1):
        section = report["sections"][position - 1]
        if section["section_id"] != section_id or section["position"] != position:
            raise ResearchTaskReportSemanticError(
                "E2p body section order or position changed"
            )
        section_units = [item for item in body_units if item["section"] == section_id]
        expected_ids = [item["narrative_unit_id"] for item in section_units]
        if section["narrative_unit_ids"] != expected_ids:
            raise ResearchTaskReportSemanticError(
                "E2p section and narrative-unit membership are not a bijection"
            )
        if [item["position"] for item in section_units] != list(
            range(1, len(section_units) + 1)
        ):
            raise ResearchTaskReportSemanticError(
                "E2p narrative positions are not canonical within a section"
            )
        flattened.extend(expected_ids)
    if flattened != list(body_by_id) or any(
        item["review_status"] != expected_review for item in body_units
    ):
        raise ResearchTaskReportSemanticError(
            "E2p body narrative order or review state is inconsistent"
        )

    special_units: list[dict[str, Any]] = []
    all_ids = set(body_by_id)
    for field, section_kind in _SPECIAL_SECTIONS:
        special = report[field]
        if special is None:
            continue
        expected_subgate = (
            "PENDING_INDEPENDENT_REVIEW" if mode == "PROPOSAL" else "APPROVED"
        )
        if (
            special["section_kind"] != section_kind
            or special["subgate_status"] != expected_subgate
        ):
            raise ResearchTaskReportSemanticError(
                "E2p special-section subgate state is inconsistent"
            )
        units = [dict(item) for item in special["narrative_units"]]
        if [item["position"] for item in units] != list(range(1, len(units) + 1)):
            raise ResearchTaskReportSemanticError(
                "E2p special-section narrative positions are not canonical"
            )
        for unit in units:
            unit_id = str(unit["narrative_unit_id"])
            if (
                unit["section"] != section_kind
                or unit["review_status"] != expected_review
                or unit_id in all_ids
            ):
                raise ResearchTaskReportSemanticError(
                    "E2p special-section narrative identity or state is inconsistent"
                )
            all_ids.add(unit_id)
        special_units.extend(units)
    return body_units, special_units


def _catalogs(packet: Mapping[str, Any]) -> dict[str, Any]:
    scopes = _unique_catalog(packet["scope_source_catalog"], "scope_item_id", "scope")
    claims = _unique_catalog(
        packet["claim_record_catalog"], "claim_record_id", "claim record"
    )
    contents = _unique_catalog(
        packet["content_unit_catalog"], "content_unit_id", "content unit"
    )
    citations = _unique_catalog(packet["citation_catalog"], "citation_id", "citation")
    artifacts = _unique_catalog(
        packet["source_artifact_catalog"], "source_artifact_id", "source Artifact"
    )
    deliveries = _unique_catalog(
        packet["delivery_context"], "delivery_item_id", "delivery row"
    )
    artifact_ids_by_reference = {
        _canonical_json_bytes(row["artifact"]): artifact_id
        for artifact_id, row in artifacts.items()
    }
    return {
        "scopes": scopes,
        "claims": claims,
        "contents": contents,
        "citations": citations,
        "artifacts": artifacts,
        "deliveries": deliveries,
        "artifact_ids_by_reference": artifact_ids_by_reference,
    }


def _unique_catalog(
    rows: Sequence[Mapping[str, Any]],
    id_field: str,
    label: str,
    *,
    require_sorted: bool = True,
) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for item in rows:
        identifier = str(item[id_field])
        if identifier in catalog:
            raise ResearchTaskReportSemanticError(f"Duplicate E2p {label} identity")
        catalog[identifier] = dict(item)
    if require_sorted and list(catalog) != sorted(catalog):
        raise ResearchTaskReportSemanticError(f"E2p {label} catalog is not canonical")
    return catalog


def _validate_narrative_unit(
    unit: Mapping[str, Any],
    *,
    catalogs: Mapping[str, Any],
) -> None:
    _validate_safe_text(str(unit["text"]), label="narrative text")
    for field in (
        "source_scope_item_ids",
        "source_scope_record_link_ids",
        "source_claim_record_ids",
        "source_content_unit_ids",
        "source_artifact_ids",
    ):
        _require_sorted_unique(unit[field], label=f"narrative {field}")

    scope_ids = tuple(str(item) for item in unit["source_scope_item_ids"])
    scope_set = set(scope_ids)
    if unit["scope"]["scope_item_ids"] != list(scope_ids):
        raise ResearchTaskReportSemanticError(
            "E2p narrative scope object differs from source scope IDs"
        )
    try:
        scope_rows = [catalogs["scopes"][scope_id] for scope_id in scope_ids]
    except KeyError as error:
        raise ResearchTaskReportSemanticError(
            "E2p narrative cites an unknown scope"
        ) from error

    link_ids = {str(item) for item in unit["source_scope_record_link_ids"]}
    allowed_link_union = {
        str(link_id)
        for row in scope_rows
        for link_id in row["scope_record_link_ids"]
    }
    if not link_ids.issubset(allowed_link_union):
        raise ResearchTaskReportSemanticError(
            "E2p narrative cites a ScopeRecordLink outside its scopes"
        )

    claim_ids = tuple(str(item) for item in unit["source_claim_record_ids"])
    claim_rows = _resolve_rows(claim_ids, catalogs["claims"], "claim record")
    for claim_id, claim in zip(claim_ids, claim_rows, strict=True):
        _require_all_scopes(scope_set, claim["allowed_scope_item_ids"], "claim record")
        if any(claim_id not in row["allowed_claim_record_ids"] for row in scope_rows):
            raise ResearchTaskReportSemanticError(
                "E2p narrative claim is not authorized by every source scope"
            )
        record_links = {str(item) for item in claim["scope_record_link_ids"]}
        if any(
            not (
                link_ids
                & record_links
                & {str(item) for item in row["scope_record_link_ids"]}
            )
            for row in scope_rows
        ):
            raise ResearchTaskReportSemanticError(
                "E2p narrative claim lacks a record-specific link for every scope"
            )
    record_link_union = {
        str(link_id)
        for claim in claim_rows
        for link_id in claim["scope_record_link_ids"]
    }
    if (not claim_rows and link_ids) or not link_ids.issubset(record_link_union):
        raise ResearchTaskReportSemanticError(
            "E2p narrative contains a link not used by its claim records"
        )

    expected_claim_scopes = [
        {
            "claim_record_id": claim_id,
            "scope": _strict_object(claim["record"]["scope"], label="claim scope"),
        }
        for claim_id, claim in zip(claim_ids, claim_rows, strict=True)
    ]
    if not _json_values_equal(
        unit["scope"]["claim_record_scopes"], expected_claim_scopes
    ):
        raise ResearchTaskReportSemanticError(
            "E2p narrative claim-record scopes are not exact"
        )

    content_ids = tuple(str(item) for item in unit["source_content_unit_ids"])
    content_rows = _resolve_rows(content_ids, catalogs["contents"], "content unit")
    for content_id, content in zip(content_ids, content_rows, strict=True):
        _require_all_scopes(scope_set, content["allowed_scope_item_ids"], "content unit")
        if (
            content["claim_record_id"] not in claim_ids
            or any(content_id not in row["allowed_content_unit_ids"] for row in scope_rows)
        ):
            raise ResearchTaskReportSemanticError(
                "E2p narrative content is not claim- and scope-bound"
            )

    artifact_ids = tuple(str(item) for item in unit["source_artifact_ids"])
    artifact_rows = _resolve_rows(artifact_ids, catalogs["artifacts"], "source Artifact")
    for artifact_id, artifact in zip(artifact_ids, artifact_rows, strict=True):
        _require_all_scopes(scope_set, artifact["allowed_scope_item_ids"], "Artifact")
        if any(artifact_id not in row["allowed_source_artifact_ids"] for row in scope_rows):
            raise ResearchTaskReportSemanticError(
                "E2p narrative Artifact is not authorized by every source scope"
            )
        source_claims = {str(item) for item in artifact["source_claim_record_ids"]}
        if source_claims and not source_claims.issubset(set(claim_ids)):
            raise ResearchTaskReportSemanticError(
                "E2p narrative Artifact names an unreferenced claim record"
            )

    _validate_claim_strength(unit, claim_rows=claim_rows)
    _validate_delivery_proof_use(unit, artifact_rows=artifact_rows)
    _validate_numeric_trace(unit, catalogs=catalogs)
    _validate_citation_trace(unit, catalogs=catalogs)


def _validate_claim_strength(
    unit: Mapping[str, Any],
    *,
    claim_rows: Sequence[Mapping[str, Any]],
) -> None:
    role = str(unit["unit_role"])
    strength = str(unit["allowed_claim_strength"])
    source_strengths = {str(item["allowed_claim_strength"]) for item in claim_rows}
    if role in {"VERBATIM", "PARAPHRASE"} and source_strengths != {strength}:
        raise ResearchTaskReportSemanticError(
            "E2p narrative claim strength differs from its source records"
        )
    if role == "SYNTHESIS" and (
        strength != "ASSOCIATION_ONLY"
        or "INFERENCE" not in {str(item["claim_record_type"]) for item in claim_rows}
        or source_strengths != {"ASSOCIATION_ONLY"}
    ):
        raise ResearchTaskReportSemanticError(
            "E2p synthesis is not backed by an admitted association-level inference"
        )
    if role in {"METHOD", "LIMITATION"} and strength != "NON_CLAIM":
        raise ResearchTaskReportSemanticError(
            "E2p method or limitation cannot carry scientific claim strength"
        )
    if role == "NEXT_STEP" and strength != "FUTURE_RESEARCH_ONLY":
        raise ResearchTaskReportSemanticError(
            "E2p next step must remain future-research-only"
        )


def _validate_delivery_proof_use(
    unit: Mapping[str, Any],
    *,
    artifact_rows: Sequence[Mapping[str, Any]],
) -> None:
    delivery_rows = [item for item in artifact_rows if item["artifact_role"] == "DELIVERY_PROOF"]
    if not delivery_rows:
        return
    if (
        unit["section"] != "DELIVERY_SCOPE_AND_EXECUTION_COVERAGE"
        or unit["allowed_claim_strength"] != "NON_CLAIM"
    ):
        raise ResearchTaskReportSemanticError(
            "E2p delivery proof is used outside non-claim delivery coverage"
        )
    if unit["numeric_token_trace"] and len(delivery_rows) == len(artifact_rows):
        raise ResearchTaskReportSemanticError(
            "E2p delivery proof cannot be the sole support for numeric text"
        )


def _validate_numeric_trace(
    unit: Mapping[str, Any],
    *,
    catalogs: Mapping[str, Any],
) -> None:
    text = str(unit["text"])
    expected = [(match.group(), match.start(), match.end()) for match in _NUMERIC_TOKEN.finditer(text)]
    traces = list(unit["numeric_token_trace"])
    actual = [
        (str(item["numeric_text"]), int(item["start"]), int(item["end"]))
        for item in traces
    ]
    if actual != expected:
        raise ResearchTaskReportSemanticError(
            "E2p numeric tokens and numeric trace are not an exact ordered match"
        )
    for trace in traces:
        source = _numeric_source(trace, unit=unit, catalogs=catalogs)
        value = _resolve_json_pointer(source, str(trace["source_json_pointer"]))
        if not _json_values_equal(value, trace["source_value"]):
            raise ResearchTaskReportSemanticError(
                "E2p numeric trace source value differs from its JSON pointer"
            )
        if not _numeric_text_matches_value(str(trace["numeric_text"]), value):
            raise ResearchTaskReportSemanticError(
                "E2p numeric text differs from its traced source value"
            )


def _numeric_source(
    trace: Mapping[str, Any],
    *,
    unit: Mapping[str, Any],
    catalogs: Mapping[str, Any],
) -> Any:
    kind = str(trace["source_object_type"])
    source_id = str(trace["source_object_id"])
    scope_set = {str(item) for item in unit["source_scope_item_ids"]}
    if kind == "CLAIM_RECORD":
        if source_id not in unit["source_claim_record_ids"]:
            raise ResearchTaskReportSemanticError("E2p numeric trace uses an unbound claim")
        return catalogs["claims"][source_id]["record"]
    if kind == "CONTENT_UNIT":
        if source_id not in unit["source_content_unit_ids"]:
            raise ResearchTaskReportSemanticError("E2p numeric trace uses unbound content")
        return catalogs["contents"][source_id]["content_unit"]
    if kind == "CITATION":
        citation = _resolve_one(source_id, catalogs["citations"], "citation")
        _require_all_scopes(scope_set, citation["allowed_scope_item_ids"], "citation")
        if (
            citation["claim_record_id"] not in unit["source_claim_record_ids"]
            or any(
                source_id not in catalogs["scopes"][scope_id]["allowed_citation_ids"]
                for scope_id in scope_set
            )
        ):
            raise ResearchTaskReportSemanticError("E2p numeric citation is claim-unbound")
        return citation["citation"]
    if kind == "SCOPE_ROW":
        if source_id not in scope_set:
            raise ResearchTaskReportSemanticError("E2p numeric trace uses another scope")
        return catalogs["scopes"][source_id]
    if kind == "DELIVERY_ROW":
        delivery = _resolve_one(source_id, catalogs["deliveries"], "delivery row")
        if (
            unit["section"] != "DELIVERY_SCOPE_AND_EXECUTION_COVERAGE"
            or not scope_set.issubset(set(delivery["source_scope_item_ids"]))
        ):
            raise ResearchTaskReportSemanticError(
                "E2p numeric delivery trace is outside its delivery scopes"
            )
        return delivery
    raise ResearchTaskReportSemanticError("Unsupported E2p numeric source kind")


def _validate_citation_trace(
    unit: Mapping[str, Any],
    *,
    catalogs: Mapping[str, Any],
) -> None:
    text = str(unit["text"])
    expected = [(match.group(), match.start(), match.end()) for match in _CITATION_MARKER.finditer(text)]
    citation_like = [match.group() for match in _CITATION_LIKE.finditer(text)]
    if citation_like != [item[0] for item in expected]:
        raise ResearchTaskReportSemanticError(
            "E2p narrative contains an unsupported citation marker"
        )
    traces = list(unit["citation_trace"])
    actual = [
        (str(item["citation_marker"]), int(item["start"]), int(item["end"]))
        for item in traces
    ]
    if actual != expected:
        raise ResearchTaskReportSemanticError(
            "E2p citation markers and citation trace are not an exact ordered match"
        )
    scope_set = {str(item) for item in unit["source_scope_item_ids"]}
    artifact_ids = {str(item) for item in unit["source_artifact_ids"]}
    for trace in traces:
        citation = _resolve_one(
            str(trace["citation_id"]), catalogs["citations"], "citation"
        )
        _require_all_scopes(scope_set, citation["allowed_scope_item_ids"], "citation")
        if (
            citation["citation_marker"] != trace["citation_marker"]
            or citation["claim_record_id"] not in unit["source_claim_record_ids"]
            or any(
                trace["citation_id"]
                not in catalogs["scopes"][scope_id]["allowed_citation_ids"]
                for scope_id in scope_set
            )
        ):
            raise ResearchTaskReportSemanticError(
                "E2p citation trace differs from its claim-bound catalog row"
            )
        required_artifacts = {
            catalogs["artifact_ids_by_reference"].get(_canonical_json_bytes(reference))
            for reference in citation["citation"]["source_artifacts"]
        }
        required_artifacts.discard(None)
        if required_artifacts and not (required_artifacts & artifact_ids):
            raise ResearchTaskReportSemanticError(
                "E2p citation trace lacks a cited source Artifact"
            )


def _validate_closed_permissions(report: Mapping[str, Any]) -> None:
    permissions = report["permissions"]
    expected_complete = report["body_status"] == "COMPLETE_BODY"
    if permissions["complete_body_generated"] is not expected_complete or any(
        permissions[field]
        for field in (
            "can_proceed_to_task_completion_decision",
            "can_mark_research_task_complete",
            "hypothesis_validated",
            "causal_conclusion_authorized",
            "clinical_utility_authorized",
            "clinical_recommendation_authorized",
        )
    ):
        raise ResearchTaskReportSemanticError("E2p report permissions exceed this gate")


def _validate_controlled_display_text(report: Mapping[str, Any]) -> None:
    if report["title"] != _CONTROLLED_TITLE:
        raise ResearchTaskReportSemanticError(
            "E2p report title is not the controlled non-narrative label"
        )
    for section in report["sections"]:
        expected = str(section["section_id"]).replace("_", " ").title()
        if section["heading"] != expected:
            raise ResearchTaskReportSemanticError(
                "E2p body heading is not the controlled structural label"
            )
    for field, section_kind in _SPECIAL_SECTIONS:
        special = report[field]
        if special is not None and special["heading"] != section_kind.title():
            raise ResearchTaskReportSemanticError(
                "E2p special-section heading is not the controlled structural label"
            )


def _resolve_rows(
    identifiers: Sequence[str],
    catalog: Mapping[str, Mapping[str, Any]],
    label: str,
) -> list[Mapping[str, Any]]:
    return [_resolve_one(identifier, catalog, label) for identifier in identifiers]


def _resolve_one(
    identifier: str,
    catalog: Mapping[str, Mapping[str, Any]],
    label: str,
) -> Mapping[str, Any]:
    try:
        return catalog[identifier]
    except KeyError as error:
        raise ResearchTaskReportSemanticError(
            f"E2p narrative cites an unknown {label}"
        ) from error


def _require_all_scopes(
    required: set[str],
    allowed: Sequence[str],
    label: str,
) -> None:
    if not required.issubset({str(item) for item in allowed}):
        raise ResearchTaskReportSemanticError(
            f"E2p {label} is not authorized for every narrative scope"
        )


def _require_sorted_unique(values: Sequence[Any], *, label: str) -> None:
    normalized = [str(item) for item in values]
    if normalized != sorted(set(normalized)):
        raise ResearchTaskReportSemanticError(f"E2p {label} is not canonical")


def _resolve_json_pointer(source: Any, pointer: str) -> Any:
    if pointer == "":
        return source
    if not pointer.startswith("/"):
        raise ResearchTaskReportSemanticError("E2p numeric trace has an invalid JSON pointer")
    current = source
    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping):
            if token not in current:
                raise ResearchTaskReportSemanticError(
                    "E2p numeric trace JSON pointer is absent"
                )
            current = current[token]
        elif isinstance(current, list):
            if not token.isascii() or not token.isdigit() or int(token) >= len(current):
                raise ResearchTaskReportSemanticError(
                    "E2p numeric trace JSON pointer index is absent"
                )
            current = current[int(token)]
        else:
            raise ResearchTaskReportSemanticError(
                "E2p numeric trace JSON pointer traverses a scalar"
            )
    return current


def _json_values_equal(left: Any, right: Any) -> bool:
    try:
        return _canonical_json_bytes(left) == _canonical_json_bytes(right)
    except ExecutionCoverageEpochError as error:
        raise ResearchTaskReportSemanticError(
            "E2p numeric source value is not strict JSON"
        ) from error


def _numeric_text_matches_value(text: str, value: Any) -> bool:
    if isinstance(value, str):
        _validate_safe_text(value, label="numeric source string")
        try:
            report_value = _numeric_decimal(text)
        except (InvalidOperation, ValueError):
            return False
        report_rate_suffix = _numeric_rate_suffix(text)
        for source_token in _NUMERIC_TOKEN.finditer(value):
            source_text = source_token.group()
            if _numeric_rate_suffix(source_text) != report_rate_suffix:
                continue
            try:
                if _numeric_decimal(source_text) == report_value:
                    return True
            except (InvalidOperation, ValueError):
                continue
        return False
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if _numeric_rate_suffix(text) is not None:
        return False
    try:
        return _numeric_decimal(text) == Decimal(str(value))
    except (InvalidOperation, ValueError):
        return False


def _validate_safe_text(value: str, *, label: str) -> None:
    if unicodedata.normalize("NFKC", value) != value:
        raise ResearchTaskReportSemanticError(
            f"E2p {label} contains an unsupported compatibility character"
        )
    for character in value:
        category = unicodedata.category(character)
        if category == "Cf" or (category == "Cc" and character not in "\n\t"):
            raise ResearchTaskReportSemanticError(
                f"E2p {label} contains an unsupported control or format character"
            )


def _numeric_decimal(text: str) -> Decimal:
    normalized = text.replace("−", "-").replace(",", "").strip()
    rate_suffix = _numeric_rate_suffix(normalized)
    if rate_suffix is not None:
        normalized = normalized.removesuffix(rate_suffix).strip()
    multiplication = re.fullmatch(
        r"([+\-]?(?:\d+(?:\.\d+)?|\.\d+))\s*[×x]\s*10\s*\^?\s*([+\-]?\d+)",
        normalized,
    )
    if multiplication:
        return Decimal(multiplication.group(1)) * (
            Decimal(10) ** int(multiplication.group(2))
        )
    return Decimal(normalized)


def _numeric_rate_suffix(text: str) -> str | None:
    normalized = text.rstrip()
    return normalized[-1] if normalized and normalized[-1] in _RATE_SUFFIXES else None


def _semantic_check_id(
    *,
    report: Mapping[str, Any],
    packet: Mapping[str, Any],
    packet_sha256: str,
    mode: str,
    checks: Sequence[Mapping[str, Any]],
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "report_id": report["report_id"],
                "report_writing_packet_id": packet["report_writing_packet_id"],
                "report_writing_packet_sha256": packet_sha256,
                "validation_mode": mode,
                "checks": list(checks),
            }
        )
    ).hexdigest()[:16]
    return f"research_task_report_semantic_check_{digest}"


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ResearchTaskReportSemanticError("E2p timestamp is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ResearchTaskReportSemanticError("E2p timestamp is not UTC")
    return parsed
