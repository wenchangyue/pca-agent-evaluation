"""Bind the native PubMed search adapter to task-journaled HTTP calls.

This produces a genuine question-bound search manifest without fabricated legacy
per-action decisions. Citation v4 authority and durable query-proof integration
remain separate prerequisites; this module does not authorize scientific claims.
"""

import json
from dataclasses import dataclass, replace
from datetime import datetime

from pca_research_agent.evidence.artifacts import EvidenceArtifactError, EvidenceArtifactStore
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter

_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


@dataclass(frozen=True)
class _RecordedResponse:
    status_code: int
    content: bytes

    def json(self):
        return json.loads(self.content)


class _SearchHTTPBridge:
    def __init__(self, caller, request, successor_authorization_sha256=None):
        self.caller, self.request = caller, request
        self.successor_authorization_sha256 = successor_authorization_sha256

    def rows(self, operation=None):
        rows = [r for r in self.caller.control.network_calls(self.caller.task_id)
                if r["request"]["node_id"] == self.request.research_question_node_id
                and r["request"]["graph_id"] == self.request.research_question_graph_id
                and r["request"]["source_decomposition_bundle_id"] == self.request.source_decomposition_bundle_id
                and r["request"]["operation"] in {"PUBMED_ESEARCH", "PUBMED_ESUMMARY"}]
        parameters = {"query": self.request.query, "retmax": self.request.retmax,
                      "sort": self.request.sort}
        searches = [r for r in rows if r["request"]["operation"] == "PUBMED_ESEARCH"
                    and r["request"]["parameters"] == parameters]
        hashes = {r["receipt_sha256"] for r in searches
                  if r["result"] is not None and r["result"]["outcome"] == "SUCCESS"}
        selected = searches + [r for r in rows if r["request"]["operation"] == "PUBMED_ESUMMARY"
                               and r["request"]["parameters"].get("search_receipt_sha256") in hashes]
        return [r for r in selected if operation is None or r["request"]["operation"] == operation]

    def get(self, url, *, params, timeout):
        if not 0 < timeout <= 20 or params.get("db") != "pubmed":
            raise ValueError("Native search transport parameters are outside policy")
        identity_keys = {"db", "email", "tool", "api_key"}
        fields = set(params) - identity_keys
        if url == _BASE + "esearch.fcgi":
            if (fields != {"term", "retmax", "sort", "retmode"} or params["retmode"] != "json"
                    or params["term"] != self.request.query
                    or params["retmax"] != self.request.retmax or params["sort"] != self.request.sort):
                raise ValueError("ESearch transport differs from the native bound request")
            operation = "PUBMED_ESEARCH"
            parameters = {"query": params["term"], "retmax": params["retmax"], "sort": params["sort"]}
        elif url == _BASE + "esummary.fcgi":
            if (fields != {"id", "retmode", "version"} or params["retmode"] != "json"
                    or params["version"] != "2.0"):
                raise ValueError("Unsupported ESummary parameters")
            sources = [r for r in self.rows("PUBMED_ESEARCH")
                       if r["result"] is not None and r["result"]["outcome"] == "SUCCESS"]
            if len(sources) != 1:
                raise ValueError("No unique task-journaled ESearch response")
            operation = "PUBMED_ESUMMARY"
            parameters = {"search_receipt_sha256": sources[0]["receipt_sha256"],
                          "pmids": params["id"].split(",")}
        else:
            raise ValueError("Search adapter cannot call another endpoint")
        row = self.caller.execute(
            source_decomposition_bundle_id=self.request.source_decomposition_bundle_id,
            graph_id=self.request.research_question_graph_id,
            node_id=self.request.research_question_node_id, operation=operation, parameters=parameters,
            successor_authorization_sha256=self.successor_authorization_sha256,
        )
        return _RecordedResponse(row["result"]["status_code"], row["result"]["response_text"].encode("utf-8"))


class _TaskSearchAdapter(PubMedEUtilitiesAdapter):
    def _get_json(self, client, url, parameters):
        payload, _ = super()._get_json(client, url, parameters)
        operation = "PUBMED_ESEARCH" if url.endswith("/esearch.fcgi") else "PUBMED_ESUMMARY"
        return payload, len(client.rows(operation))

    def _retrieval_timestamp(self):
        rows = self._client.rows()
        return max(datetime.fromisoformat(r["result"]["received_at_utc"])
                   for r in rows if r["result"] is not None).isoformat()


class _TaskSearchStore(EvidenceArtifactStore):
    def persist_pubmed_execution(self, **kwargs):
        manifest, task_id = kwargs["manifest"], kwargs["task_id"]
        target = self.root / task_id / "evidence" / manifest.manifest_id
        if target.exists():
            existing = self.load_evidence_manifest(task_id=task_id, manifest_id=manifest.manifest_id)
            expected = replace(manifest, task_id=task_id,
                               artifact_index_relative_path=existing.artifact_index_relative_path,
                               raw_response_artifacts=existing.raw_response_artifacts)
            # The deep loader validates raw bytes against manifest hashes.
            # All new values, including raw hashes/time/attempts, must match.
            if existing != expected:
                raise EvidenceArtifactError("Task search replay differs from the native artifact")
            return existing
        return super().persist_pubmed_execution(**kwargs)


def search_confirmed_pubmed(caller, request: QuestionBoundPubMedSearchRequest, *, successor_authorization_sha256=None):
    """Native manifest plus verified task HTTP history; no legacy access grant."""
    if not isinstance(request, QuestionBoundPubMedSearchRequest):
        raise TypeError("Task PubMed search requires a question-bound request")
    adapter = _TaskSearchAdapter(
        email=caller._email, api_key=caller._api_key,
        client=_SearchHTTPBridge(caller, request, successor_authorization_sha256),
        max_attempts=1, enforce_rate_limit=False,
    )
    # The task caller, not ambient environment variables, owns credentials.
    adapter._api_key = caller._api_key or ""
    return adapter.search(request, task_id=caller.task_id,
                          artifact_store=_TaskSearchStore(caller.control._runs_root))
