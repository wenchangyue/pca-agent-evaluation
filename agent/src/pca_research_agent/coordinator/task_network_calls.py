"""Recoverable PubMed HTTP calls under the one confirmed native task boundary.

The caller chooses queries inside that boundary. This adapter journals raw
responses; it does not replace citation verification or durable query proof.
"""

from datetime import UTC, datetime
from urllib.parse import quote, quote_plus

from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.coordinator.task_network_contract import (
    MAX_RESPONSE_BYTES,
    assess_recorded_response,
    digest,
    network_unit,
)
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient

_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


class TaskNetworkTransportError(RuntimeError):
    """An uncertain HTTP outcome; deliberately excludes transport error text."""


class TaskNetworkCaller:
    def __init__(self, *, runs_root, task_id, client: GlobalNCBIHTTPClient, email: str,
                 api_key: str | None = None):
        if not isinstance(client, GlobalNCBIHTTPClient):
            raise TypeError("Task HTTP calls require the pinned shared NCBI transport")
        if not isinstance(email, str) or "@" not in email or any(c.isspace() for c in email):
            raise ValueError("NCBI contact email required")
        self.control = TaskBudgetControlStore(runs_root)
        self.task_id = task_id
        self.client = client
        self._email = email
        self._api_key = api_key
        self._credential_values = {
            encoded for value in (email, api_key) if value
            for encoded in (value, quote(value, safe=""), quote_plus(value))
        }

    def execute(self, *, source_decomposition_bundle_id, graph_id, node_id, operation, parameters,
                successor_authorization_sha256=None):
        identity = {
            "schema_version": "1.0.0", "task_id": self.task_id,
            "source_decomposition_bundle_id": source_decomposition_bundle_id,
            "graph_id": graph_id, "node_id": node_id, "operation": operation,
            "parameters": parameters,
        }
        if successor_authorization_sha256 is not None:
            identity.update(schema_version="1.1.0",
                            successor_authorization_sha256=successor_authorization_sha256)
        # Canonical roundtrip freezes caller-owned nested parameters before I/O.
        import json
        identity = json.loads(json.dumps(identity, allow_nan=False))
        if any(value in json.dumps(identity) for value in self._credential_values):
            raise ValueError("Credential value in task network request")
        confirmation = self.control.confirmed_boundary(self.task_id)
        boundary = confirmation["packet"]["front_door"]["task_boundary"]
        while True:
            rows = self.control.network_calls(self.task_id)
            pending = [row for row in rows if row["result"] is None]
            if pending:
                request_identity = {k: v for k, v in pending[0]["request"].items() if k != "attempt_index"}
                if request_identity != identity:
                    raise ValueError("A different network operation is pending")
                ref = self.control.pending_network_receipt(self.task_id)
                if ref is None:
                    raise ValueError("Network outcome unresolved; transport must not repeat")
                self.control.settle_network_call(self.task_id, ref)
                continue
            self.control.assert_scientific_can_continue(self.task_id)
            prior = [row for row in rows if network_unit(row["request"]) == network_unit(identity)]
            success = [row for row in prior if row["result"]["outcome"] == "SUCCESS"]
            if success:
                source = {k: v for k, v in success[0]["request"].items() if k != "attempt_index"}
                if source != identity:
                    raise ValueError("Successful network unit cannot be replaced or repeated")
                return success[0]
            request = {**identity, "attempt_index": len(prior) + 1}
            self.control.reserve_network_call(self.task_id, request)
            url, params = self._http_request(request)
            # Unknown transport outcomes remain pending. Only an exact landed
            # response authorizes settlement; no exception creates a free retry.
            try:
                response = self.client.get(url, params=params, timeout=20)
                content, status_code = response.content, response.status_code
            except Exception:  # noqa: BLE001 - untrusted transport errors may expose credentials
                # HTTP exception strings can contain the full credential-bearing
                # URL. Never expose/persist that string or its chained traceback.
                raise TaskNetworkTransportError("HTTP outcome unresolved; no blind retry") from None
            if not isinstance(content, bytes) or len(content) > MAX_RESPONSE_BYTES:
                raise ValueError("HTTP response exceeds the bounded receipt contract")
            text = content.decode("utf-8")
            if any(value in text for value in self._credential_values):
                raise ValueError("Credential value in HTTP response; unsafe receipt not persisted")
            receipt = {
                "schema_version": "1.0.0", "task_id": self.task_id,
                "request_sha256": digest(request), "status_code": status_code,
                "response_text": text, "received_at_utc": datetime.now(UTC).isoformat(),
                **assess_recorded_response(request, boundary, status_code, text, rows=rows),
            }
            ref = self.control.record_network_receipt(self.task_id, receipt)
            self.control.settle_network_call(self.task_id, ref)

    def _http_request(self, request):
        operation, source = request["operation"], request["parameters"]
        params = {"db": "pubmed", "email": self._email, "tool": "pca_research_agent"}
        if self._api_key:
            params["api_key"] = self._api_key
        if operation == "PUBMED_ESEARCH":
            params.update(term=source["query"], retmax=source["retmax"],
                          sort=source["sort"], retmode="json")
            endpoint = "esearch.fcgi"
        elif operation == "PUBMED_ESUMMARY":
            params.update(id=",".join(source["pmids"]), retmode="json", version="2.0")
            endpoint = "esummary.fcgi"
        else:
            params.update(id=",".join(source["pmids"]), retmode="xml")
            endpoint = "efetch.fcgi"
        return _BASE + endpoint, params
