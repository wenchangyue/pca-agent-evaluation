"""Pure replay rules for task-bound PubMed HTTP operations.

No transport or mutable journal lives here. The Coordinator owns both model
and HTTP intents; response classification never grants claim admission.
"""

import hashlib
import json
import re
from dataclasses import asdict
from datetime import datetime

from pca_research_agent.coordinator.reviewed_task_source import verified_reviewed_bundle
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationMode,
    compile_query_semantic_contract,
    evaluate_query_semantics,
    extract_pubmed_query_diagnostics,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

MAX_RESPONSE_BYTES = 2_000_000
OPERATIONS = {"PUBMED_ESEARCH", "PUBMED_ESUMMARY", "PUBMED_EFETCH"}


def digest(value):
    return hashlib.sha256(canonical_json_bytes(
        value, error_type=ValueError, error_message="Invalid task network record",
    )).hexdigest()


def assert_network_open(rows, max_attempts):
    if any(row["result"] is None for row in rows):
        raise ValueError("Network outcome unresolved; no parallel work or blind retry")
    if any(row["result"]["outcome"] == "BLOCKED" for row in rows):
        raise ValueError("A network boundary/response failure blocks further execution")
    units = {(r["request"]["node_id"], r["request"]["operation"]) for r in rows}
    for node, operation in units:
        failed = [r for r in rows if r["request"]["node_id"] == node
                  and r["request"]["operation"] == operation and r["result"]["outcome"] == "FAILED"]
        if len(failed) >= max_attempts:
            raise ValueError("Network attempts exhausted; task must stop")


def validate_network_request(*, root, task_id, confirmation, budget, request, rows, successors=()):
    if confirmation is None or budget is None:
        raise ValueError("Network requires a confirmed task boundary and envelope")
    fields = {"schema_version", "task_id", "source_decomposition_bundle_id",
              "graph_id", "node_id", "operation", "parameters", "attempt_index"}
    successor_id = request.get("successor_authorization_sha256")
    if request.get("schema_version") == "1.1.0":
        fields.add("successor_authorization_sha256")
    if set(request) != fields:
        raise ValueError("Invalid task network request fields")
    if request["schema_version"] not in {"1.0.0", "1.1.0"} or request["task_id"] != task_id:
        raise ValueError("Network request identity mismatch")
    boundary = confirmation["packet"]["front_door"]["task_boundary"]
    assert_network_open(rows, boundary["max_attempts"])
    bundle = verified_reviewed_bundle(
        root=root, task_id=task_id, confirmation=confirmation, budget=budget,
        decomposition_bundle_id=request["source_decomposition_bundle_id"],
    )
    if (boundary["network_scope"] != ["NCBI_EUTILS"]
            or boundary["data_scope"] != {
                "allowed_sources": ["PUBMED_METADATA_AND_ABSTRACTS"],
                "public_dataset_download": False, "public_dataset_analysis": False,
                "dataset_passport_required": False,
            }):
        raise ValueError("Network source is outside the literature-only boundary")
    nodes = [n for n in bundle.question_graph["nodes"] if n["node_id"] == request["node_id"]]
    if (request["graph_id"] != bundle.question_graph["graph_id"] or len(nodes) != 1
            or "evidence_search" not in nodes[0]["candidate_capability_classes"]):
        raise ValueError("Network request is not bound to a reviewed search node")
    operation = request["operation"]
    if operation not in OPERATIONS:
        raise ValueError("Network operation outside the allowlist")
    if request["schema_version"] == "1.1.0":
        grants = [s for s in successors if s["authorization_sha256"] == successor_id
                  and s["node_id"] == request["node_id"]]
        if len(grants) != 1:
            raise ValueError("Missing exact successor authorization")
        if operation == "PUBMED_ESEARCH" and request["parameters"] != grants[0]["parameters"]:
            raise ValueError("Successor query differs from its authorization")
    prior = [r for r in rows if network_unit(r["request"]) == network_unit(request)]
    if (any(r["result"]["outcome"] == "SUCCESS" for r in prior)
            or type(request["attempt_index"]) is not int
            or request["attempt_index"] != len(prior) + 1
            or request["attempt_index"] > boundary["max_attempts"]):
        raise ValueError("Network attempt index or successful replay mismatch")
    parameters = request["parameters"]
    if not isinstance(parameters, dict):
        raise TypeError("Invalid network parameters")
    if operation == "PUBMED_ESEARCH":
        if (set(parameters) != {"query", "retmax", "sort"}
                or type(parameters["retmax"]) is not int
                or not 1 <= parameters["retmax"] <= boundary["retrieval_limits"]["retmax"]
                or parameters["sort"] not in {"relevance", "pub_date"}
                or not isinstance(parameters["query"], str)
                or not 1 <= len(parameters["query"]) <= 4096):
            raise ValueError("Invalid or out-of-bound ESearch parameters")
        contract = compile_query_semantic_contract(
            parameters["query"], validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        )
        if contract.compile_status != "SUPPORTED":
            raise ValueError("Query cannot satisfy the prospective semantic gate")
    else:
        if set(parameters) != {"search_receipt_sha256", "pmids"}:
            raise ValueError("Follow-up network call needs an exact ESearch receipt")
        sources = [r for r in rows if r["receipt_sha256"] == parameters["search_receipt_sha256"]]
        if (len(sources) != 1 or sources[0]["request"]["operation"] != "PUBMED_ESEARCH"
                or sources[0]["request"]["node_id"] != request["node_id"]
                or sources[0]["request"]["source_decomposition_bundle_id"] != bundle.decomposition_bundle_id
                or sources[0]["request"].get("successor_authorization_sha256") != successor_id
                or sources[0]["result"]["outcome"] != "SUCCESS"
                or not parameters["pmids"]
                or parameters["pmids"] != sources[0]["result"]["assessment"]["pmids"]):
            raise ValueError("Follow-up PMIDs differ from the verified ESearch result")
    return boundary


def network_unit(request):
    return (request["node_id"], request["operation"], request.get("successor_authorization_sha256"))


def assess_recorded_response(request, boundary, status_code, response_text, *, rows=()):
    """Apply a cumulative record cap to explicitly versioned successor searches."""
    if request.get("schema_version") != "1.1.0":
        return assess_network_response(request, boundary, status_code, response_text)
    result = assess_network_response(request, boundary, status_code, response_text,
                                     comparison_version="PUBMED_ASCII_CASE_V2")
    if request["operation"] == "PUBMED_ESEARCH" and result["outcome"] == "SUCCESS":
        previous = {pmid for row in rows
                    if row["request"]["operation"] == "PUBMED_ESEARCH"
                    and row["result"] is not None and row["result"]["outcome"] == "SUCCESS"
                    for pmid in row["result"]["assessment"]["pmids"]}
        total = len(previous | set(result["assessment"]["pmids"]))
        if total > boundary["retrieval_limits"]["max_records"]:
            return {"outcome": "BLOCKED", "assessment": {
                "reason": "CUMULATIVE_RETRIEVAL_LIMIT_EXCEEDED", "unique_records": total}}
        result["assessment"]["cumulative_unique_records"] = total
    return result


def assess_network_response(request, boundary, status_code, response_text, *, comparison_version="EXACT_V1"):
    """Classify landed bytes; invalid content is retained as a blocked result."""
    if status_code in {429, 500, 502, 503, 504}:
        return {"outcome": "FAILED", "assessment": {"reason": "RETRYABLE_HTTP_STATUS"}}
    if status_code != 200:
        return {"outcome": "BLOCKED", "assessment": {"reason": "HTTP_STATUS_NOT_OK"}}
    if request["operation"] != "PUBMED_ESEARCH":
        # Format/identity/retraction checks remain with native citation/summary
        # adapters. This SUCCESS states only that bounded HTTP bytes landed.
        return {"outcome": "SUCCESS", "assessment": {"reason": "HTTP_RESPONSE_RECORDED"}}
    try:
        raw = json.loads(response_text)
        result = raw["esearchresult"]
        count_text, pmids = result["count"], result["idlist"]
        if (not isinstance(count_text, str) or not re.fullmatch(r"[0-9]+", count_text)
                or not isinstance(pmids, list)
                or any(not isinstance(p, str) or not re.fullmatch(r"[1-9][0-9]*", p) for p in pmids)
                or len(pmids) != len(set(pmids))):
            raise ValueError("Invalid count/PMIDs")
        count = int(count_text)
        limits = boundary["retrieval_limits"]
        if (count > limits["maximum_unbounded_total_count"]
                or len(pmids) != min(count, request["parameters"]["retmax"])
                or result.get("retstart") != "0"
                or len(pmids) > min(request["parameters"]["retmax"], limits["max_records"])):
            return {"outcome": "BLOCKED", "assessment": {"reason": "RETRIEVAL_LIMIT_EXCEEDED"}}
        contract = compile_query_semantic_contract(
            request["parameters"]["query"], validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        )
        diagnostics = extract_pubmed_query_diagnostics(raw, raw_esearch_artifact={
            "sha256": hashlib.sha256(response_text.encode("utf-8")).hexdigest(),
            "source": "inline_http_receipt_response_text",
        })
        assessment = evaluate_query_semantics(
            contract=contract, diagnostics=diagnostics,
            search_manifest_query_translation=result.get("querytranslation"),
            comparison_version=comparison_version,
        )
        return {"outcome": "SUCCESS" if assessment.prospective_pass else "BLOCKED",
                "assessment": {"reason": "QUERY_SEMANTICS", "total_count": count, "pmids": pmids,
                               "semantic": {**asdict(assessment), "status": assessment.status.value}}}
    except (KeyError, TypeError, ValueError):
        return {"outcome": "BLOCKED", "assessment": {"reason": "INVALID_ESEARCH_RESPONSE"}}


def validate_network_receipt(request, boundary, receipt, *, rows=()):
    if receipt.get("schema_version") == "1.1.0":
        if (receipt.get("comparison_version") != "PUBMED_ASCII_CASE_V2"
                or not re.fullmatch(r"[0-9a-f]{64}", receipt.get("original_receipt_sha256", ""))):
            raise ValueError("Invalid versioned query revalidation")
        base = {k: v for k, v in receipt.items()
                if k not in {"comparison_version", "original_receipt_sha256"}}
        base["schema_version"] = "1.0.0"
        # Validate structural/source fields under the original contract, then
        # compare the explicitly versioned assessment separately.
        legacy = assess_network_response(request, boundary, base["status_code"], base["response_text"])
        validate_network_receipt(request, boundary, {**base, **legacy})
        expected = assess_network_response(request, boundary, base["status_code"], base["response_text"],
                                           comparison_version="PUBMED_ASCII_CASE_V2")
        if digest({k: base[k] for k in expected}) != digest(expected):
            raise ValueError("Versioned HTTP assessment differs from its response")
        return
    if (set(receipt) != {"schema_version", "task_id", "request_sha256", "status_code",
                         "response_text", "received_at_utc", "outcome", "assessment"}
            or receipt["schema_version"] != "1.0.0"
            or receipt["task_id"] != request["task_id"]
            or receipt["request_sha256"] != digest(request)
            or type(receipt["status_code"]) is not int
            or not 100 <= receipt["status_code"] <= 599
            or not isinstance(receipt["response_text"], str)
            or len(receipt["response_text"].encode("utf-8")) > MAX_RESPONSE_BYTES):
        raise ValueError("Invalid bounded HTTP receipt")
    timestamp = datetime.fromisoformat(receipt["received_at_utc"])
    if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0:
        raise ValueError("HTTP receipt timestamp must be UTC")
    expected = assess_recorded_response(request, boundary, receipt["status_code"], receipt["response_text"], rows=rows)
    if digest({key: receipt[key] for key in expected}) != digest(expected):
        raise ValueError("HTTP receipt assessment differs from its actual response")


def revalidate_case_response(request, rows, boundary):
    """One explicit local reassessment; never another HTTP attempt or query."""
    if (set(request) != {"schema_version", "task_id", "kind", "source_receipt_sha256", "operator_id"}
            or request["schema_version"] != "1.0.0"
            or request["kind"] != "PUBMED_CASE_REVALIDATION"
            or not isinstance(request["operator_id"], str) or not request["operator_id"].strip()
            or not rows or any(r["result"] is None for r in rows)):
        raise ValueError("Invalid query revalidation request")
    row = rows[-1]
    old = row["result"]
    if (row["receipt_sha256"] != request["source_receipt_sha256"]
            or row["request"]["task_id"] != request["task_id"]
            or row["request"]["operation"] != "PUBMED_ESEARCH"
            or old["schema_version"] != "1.0.0" or old["outcome"] != "BLOCKED"
            or old["assessment"].get("reason") != "QUERY_SEMANTICS"):
        raise ValueError("Only the latest original blocked query may be revalidated")
    validate_network_receipt(row["request"], boundary, old)
    assessment = assess_network_response(row["request"], boundary, old["status_code"], old["response_text"],
                                         comparison_version="PUBMED_ASCII_CASE_V2")
    if assessment["outcome"] != "SUCCESS":
        raise ValueError("Case-only reassessment does not resolve the semantic failure")
    return {**old, **assessment, "schema_version": "1.1.0",
            "comparison_version": "PUBMED_ASCII_CASE_V2",
            "original_receipt_sha256": row["receipt_sha256"]}
