from types import SimpleNamespace

from pca_research_agent.coordinator.task_pubmed_search import _SearchHTTPBridge


def test_query_rounds_keep_summary_and_attempt_accounting_separate():
    def row(operation, parameters, receipt, graph="g"):
        return {"request": {"node_id": "n", "graph_id": graph,
                            "source_decomposition_bundle_id": "b",
                            "operation": operation, "parameters": parameters},
                "receipt_sha256": receipt, "result": {"outcome": "SUCCESS"}}
    current = {"query": "new", "retmax": 20, "sort": "relevance"}
    rows = [row("PUBMED_ESEARCH", {**current, "query": "old"}, "old"),
            row("PUBMED_ESUMMARY", {"search_receipt_sha256": "old"}, "old_summary"),
            row("PUBMED_ESEARCH", current, "new"),
            row("PUBMED_ESUMMARY", {"search_receipt_sha256": "new"}, "new_summary"),
            row("PUBMED_ESEARCH", current, "other_graph", graph="other")]
    caller = SimpleNamespace(task_id="t", control=SimpleNamespace(network_calls=lambda _: rows))
    request = SimpleNamespace(research_question_node_id="n", research_question_graph_id="g",
                              source_decomposition_bundle_id="b", **current)
    bridge = _SearchHTTPBridge(caller, request)
    assert [r["receipt_sha256"] for r in bridge.rows()] == ["new", "new_summary"]
    assert len(bridge.rows("PUBMED_ESEARCH")) == 1
    assert len(bridge.rows("PUBMED_ESUMMARY")) == 1
