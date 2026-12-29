"""Validate explicit bounded search continuation without changing old evidence.

This authorizes a specified additional query only. It neither resets the model
envelope nor promotes diagnostic candidates into native scientific evidence.
"""

from pca_research_agent.coordinator.task_network_contract import assert_network_open
from pca_research_agent.coordinator.task_query_planning import (
    DISEASE_TERMS,
    validate_query_candidate,
)


def validate_successor(request, *, task_id, confirmation, budget, rows, prior):
    fields = {"schema_version", "task_id", "kind", "source_receipt_sha256",
              "parameters", "researcher_id", "approval"}
    if (set(request) != fields or request["schema_version"] != "1.0.0"
            or request["task_id"] != task_id or request["kind"] != "SEARCH_SUCCESSOR"
            or confirmation is None or budget is None
            or any(not isinstance(request[k], str) or not request[k].strip()
                   for k in ("researcher_id", "approval"))):
        raise ValueError("Invalid search successor authorization")
    budget.assert_can_continue()
    boundary = confirmation["packet"]["front_door"]["task_boundary"]
    assert_network_open(rows, boundary["max_attempts"])
    sources = [r for r in rows if r["receipt_sha256"] == request["source_receipt_sha256"]
               and r["request"]["operation"] == "PUBMED_ESEARCH"
               and r["result"] is not None and r["result"]["outcome"] == "SUCCESS"]
    if len(sources) != 1:
        raise ValueError("Successor requires an exact successful predecessor")
    source = sources[0]["request"]
    node = source["node_id"]
    if any(p["node_id"] == node for p in prior):
        raise ValueError("One bounded successor per question; no continuation loop")
    params = request["parameters"]
    if (not isinstance(params, dict) or set(params) != {"query", "retmax", "sort"}
            or type(params["retmax"]) is not int
            or not 1 <= params["retmax"] <= boundary["retrieval_limits"]["retmax"]
            or params["sort"] not in {"relevance", "pub_date"}
            or any(r["request"]["operation"] == "PUBMED_ESEARCH"
                   and r["request"]["node_id"] == node
                   and r["request"]["parameters"].get("query") == params["query"] for r in rows)):
        raise ValueError("Invalid, repeated or out-of-bound successor query")
    graph = confirmation["packet"]["front_door"]["research_question_graph"]
    genes = [s["normalized_name"] for s in graph["intent"]["subjects"]
             if s["subject_type"] == "gene_or_protein"
             and s["identity_status"] == "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"]
    if len(genes) != 1 or graph["graph_id"] != source["graph_id"]:
        raise ValueError("Successor requires the same reviewed single-gene graph")
    context = {"workflow_id": "task_query_plan_" + "0" * 16, "source_plan_sha256": "0" * 64}
    validate_query_candidate({"schema_version": "1.0.0", **context,
        "queries": [{"question_node_id": node, "query": params["query"],
                     "rationale": request["approval"]}]},
        {"task_context": context, "external_data": {"verified_gene": genes[0],
         "disease_terms": list(DISEASE_TERMS), "retrieval_limits": boundary["retrieval_limits"]},
         "output_contract": {"question_node_ids": [node]}})
    return {"node_id": node, "source_receipt_sha256": request["source_receipt_sha256"],
            "parameters": dict(params), "max_unique_records": boundary["retrieval_limits"]["max_records"]}
