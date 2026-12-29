from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from jsonschema import Draft202012Validator

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactError,
    EvidenceArtifactIntegrityError,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.models import (
    EvidenceManifestStatus,
    PubMedSearchRequest,
)
from pca_research_agent.evidence.pubmed import (
    EvidenceConfigurationError,
    EvidenceTransportError,
    PubMedEUtilitiesAdapter,
    _redact_sensitive_query_parameters,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        return self._payload

    @property
    def content(self) -> bytes:
        if isinstance(self._payload, bytes):
            return self._payload
        return json.dumps(self._payload).encode()


class _FakeClient:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any],
        timeout: float,
    ) -> _FakeResponse:
        del timeout
        self.calls.append((url, dict(params)))
        if not self._responses:
            raise AssertionError("Unexpected HTTP request")
        return self._responses.pop(0)


def _esearch(ids: list[str], count: int | None = None) -> dict[str, object]:
    return {
        "header": {"type": "esearch", "version": "0.3"},
        "esearchresult": {
            "count": str(len(ids) if count is None else count),
            "retmax": str(len(ids)),
            "retstart": "0",
            "idlist": ids,
            "querytranslation": '"prostatic neoplasms"[MeSH Terms]',
        },
    }


def _esummary(ids: list[str]) -> dict[str, object]:
    result: dict[str, object] = {"uids": ids}
    for pmid in ids:
        result[pmid] = {
            "uid": pmid,
            "pubdate": "2026",
            "source": "Cancer Research",
            "fulljournalname": "Cancer Research",
            "authors": [{"name": "Example A"}, {"name": "Example B"}],
            "title": f"Verified fixture article {pmid}.",
            "pubtype": ["Journal Article"],
            "articleids": [
                {"idtype": "pubmed", "value": pmid},
                {"idtype": "doi", "value": f"10.0000/fixture.{pmid}"},
                {"idtype": "pmc", "value": f"PMC{pmid}"},
            ],
        }
    return {"header": {"type": "esummary", "version": "0.3"}, "result": result}


class PubMedEvidenceTests(unittest.TestCase):
    def test_pmc_discovery_and_full_text_requests_are_fixed(self) -> None:
        id_payload = {
            "status": "ok",
            "records": [
                {
                    "requested-id": "111",
                    "pmid": 111,
                    "pmcid": "PMC999",
                    "doi": "10.0000/example",
                }
            ],
        }
        oa_xml = b'<OA><records><record id="PMC999"/></records></OA>'
        full_text_xml = b"<pmc-articleset><article/></pmc-articleset>"
        client = _FakeClient(
            [
                _FakeResponse(200, id_payload),
                _FakeResponse(200, oa_xml),
                _FakeResponse(200, full_text_xml),
            ]
        )
        adapter = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=client,
            enforce_rate_limit=False,
        )
        converted, attempts = adapter.resolve_pmc_ids(["111"])
        oa_result, _ = adapter.fetch_pmc_oa_status("pmc999")
        full_text_result, _ = adapter.fetch_pmc_full_text_xml("PMC999")

        self.assertEqual(converted, id_payload)
        self.assertEqual(attempts, 1)
        self.assertEqual(oa_result, oa_xml)
        self.assertEqual(full_text_result, full_text_xml)
        self.assertEqual(
            client.calls[0][0],
            "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/",
        )
        self.assertEqual(client.calls[0][1]["idtype"], "pmid")
        self.assertEqual(client.calls[0][1]["ids"], "111")
        self.assertEqual(
            client.calls[1],
            (
                "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi",
                {"id": "PMC999"},
            ),
        )
        self.assertEqual(
            client.calls[2][1]["db"],
            "pmc",
        )
        self.assertEqual(client.calls[2][1]["id"], "999")
        self.assertEqual(client.calls[2][1]["email"], "researcher@example.org")

    def test_pmc_request_identity_is_strict(self) -> None:
        adapter = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=_FakeClient([]),
            enforce_rate_limit=False,
        )
        with self.assertRaisesRegex(ValueError, "numeric"):
            adapter.resolve_pmc_ids(["PMC111"])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            adapter.resolve_pmc_ids(["111", "111"])
        with self.assertRaisesRegex(ValueError, "PMCID"):
            adapter.fetch_pmc_oa_status("../PMC111")

    def test_http_log_redaction_removes_contact_and_api_key(self) -> None:
        contact = "private.researcher%40example.org"
        api_key = "fixture-secret-key"
        redacted = _redact_sensitive_query_parameters(
            f"GET https://example.test/path?db=pubmed&email={contact}&api_key={api_key}"
        )
        self.assertNotIn(contact, redacted)
        self.assertNotIn(api_key, redacted)
        self.assertIn("email=[REDACTED]", redacted)
        self.assertIn("api_key=[REDACTED]", redacted)

    def test_request_rejects_invalid_limits_and_sort(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 1 and 100"):
            PubMedSearchRequest(query="prostate cancer", retmax=101)
        with self.assertRaisesRegex(ValueError, "sort"):
            PubMedSearchRequest(query="prostate cancer", sort="newest")

    def test_adapter_requires_contact_email(self) -> None:
        with (
            patch.dict(
                os.environ,
                {"NCBI_EMAIL": "", "NCBI_API_KEY": ""},
                clear=False,
            ),
            self.assertRaisesRegex(EvidenceConfigurationError, "NCBI_EMAIL"),
        ):
            PubMedEUtilitiesAdapter(email="", api_key="", client=_FakeClient([]))

    def test_search_normalizes_and_validates_pubmed_metadata(self) -> None:
        client = _FakeClient(
            [
                _FakeResponse(200, _esearch(["111", "222"], count=20)),
                _FakeResponse(200, _esummary(["111", "222"])),
            ]
        )
        manifest = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=client,
            enforce_rate_limit=False,
        ).search(
            PubMedSearchRequest(
                query='"prostate cancer"[Title/Abstract] AND NEPC[Title/Abstract]',
                retmax=2,
            )
        )
        self.assertEqual(manifest.status, EvidenceManifestStatus.COMPLETE)
        self.assertEqual(manifest.total_count, 20)
        self.assertEqual(manifest.returned_count, 2)
        self.assertEqual(manifest.records[0].pmid, "111")
        self.assertEqual(manifest.records[0].doi, "10.0000/fixture.111")
        self.assertEqual(manifest.records[0].pmcid, "PMC111")
        self.assertEqual(len(manifest.raw_response_sha256), 2)
        self.assertEqual(manifest.request_count, 2)
        self.assertEqual(client.calls[0][1]["tool"], "prostate_cancer_research_agent")
        self.assertEqual(client.calls[0][1]["email"], "researcher@example.org")

    def test_search_persists_atomic_artifact_bundle(self) -> None:
        email = "private.researcher@example.org"
        api_key = "fixture-secret-key"
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            manifest = PubMedEUtilitiesAdapter(
                email=email,
                api_key=api_key,
                client=_FakeClient(
                    [
                        _FakeResponse(200, _esearch(["111", "222"], count=20)),
                        _FakeResponse(200, _esummary(["111", "222"])),
                    ]
                ),
                enforce_rate_limit=False,
            ).search(
                PubMedSearchRequest(query="prostate cancer", retmax=2),
                artifact_store=store,
                task_id="unit-pubmed-artifacts",
            )

            self.assertEqual(manifest.schema_version, "1.1.0")
            self.assertEqual(manifest.task_id, "unit-pubmed-artifacts")
            self.assertEqual(len(manifest.raw_response_artifacts), 2)
            self.assertEqual(
                tuple(item.sha256 for item in manifest.raw_response_artifacts),
                manifest.raw_response_sha256,
            )
            self.assertEqual(
                store.verify(manifest),
                (
                    "RAW_RESPONSE_FILES_MATCH_MANIFEST",
                    "ARTIFACT_INDEX_MATCHES_MANIFEST",
                    "PERSISTED_MANIFEST_MATCHES_RETURN_VALUE",
                ),
            )
            self.assertIsNotNone(manifest.artifact_index_relative_path)

            all_content = b"".join(path.read_bytes() for path in store.root.rglob("*.json"))
            self.assertNotIn(email.encode(), all_content)
            self.assertNotIn(api_key.encode(), all_content)
            for path in store.root.rglob("*.json"):
                self.assertEqual(path.stat().st_mode & 0o077, 0)

            index = json.loads(
                (store.root / str(manifest.artifact_index_relative_path)).read_text(
                    encoding="utf-8"
                )
            )
            schema = json.loads(
                (PROJECT_ROOT / "schemas" / "evidence_artifact_index.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(index)
            self.assertEqual(set(index), set(schema["required"]))
            self.assertEqual(index["credential_scan"]["status"], "PASS")
            manifest_schema = json.loads(
                (PROJECT_ROOT / "schemas" / "evidence_search_manifest.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            Draft202012Validator(manifest_schema).validate(manifest.to_dict())

    def test_zero_hit_search_persists_only_esearch(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            search_payload = _esearch([], count=0)
            manifest = PubMedEUtilitiesAdapter(
                email="researcher@example.org",
                client=_FakeClient([_FakeResponse(200, search_payload)]),
                enforce_rate_limit=False,
            ).search(
                PubMedSearchRequest(query='"impossible fixture"[Title]'),
                artifact_store=store,
                task_id="unit-zero-hit",
            )
            self.assertEqual(len(manifest.raw_response_artifacts), 1)
            self.assertEqual(
                manifest.raw_response_artifacts[0].artifact_type,
                "ncbi_esearch_response",
            )
            store.verify(manifest)
            with self.assertRaisesRegex(EvidenceArtifactError, "already exists"):
                store.persist_pubmed_execution(
                    task_id="unit-zero-hit",
                    manifest=manifest,
                    raw_payloads=(("esearch", search_payload),),
                    forbidden_values=("researcher@example.org",),
                )

    def test_artifact_store_rejects_unsafe_task_id_before_network(self) -> None:
        client = _FakeClient([])
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            with self.assertRaisesRegex(EvidenceArtifactError, "task_id"):
                PubMedEUtilitiesAdapter(
                    email="researcher@example.org",
                    client=client,
                    enforce_rate_limit=False,
                ).search(
                    PubMedSearchRequest(query="prostate cancer"),
                    artifact_store=store,
                    task_id="../escape",
                )
        self.assertFalse(client.calls)

    def test_artifact_store_rejects_echoed_credential_without_writing(self) -> None:
        email = "private.researcher@example.org"
        payload = _esearch([], count=0)
        payload["upstream_debug"] = {"contact": email}
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            with self.assertRaisesRegex(EvidenceArtifactError, "credential value"):
                PubMedEUtilitiesAdapter(
                    email=email,
                    client=_FakeClient([_FakeResponse(200, payload)]),
                    enforce_rate_limit=False,
                ).search(
                    PubMedSearchRequest(query="prostate cancer"),
                    artifact_store=store,
                    task_id="unit-credential-echo",
                )
            self.assertFalse(store.root.exists())

    def test_artifact_verification_detects_tampering(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            manifest = PubMedEUtilitiesAdapter(
                email="researcher@example.org",
                client=_FakeClient([_FakeResponse(200, _esearch([], count=0))]),
                enforce_rate_limit=False,
            ).search(
                PubMedSearchRequest(query="prostate cancer"),
                artifact_store=store,
                task_id="unit-tamper-check",
            )
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "do not match raw_response_sha256",
            ):
                store.verify(
                    replace(
                        manifest,
                        raw_response_sha256=("0" * 64,),
                    )
                )
            raw_path = store.root / manifest.raw_response_artifacts[0].relative_path
            raw_path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "byte size mismatch|SHA-256 mismatch",
            ):
                store.verify(manifest)

    def test_artifact_store_and_task_id_must_be_supplied_together(self) -> None:
        adapter = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=_FakeClient([]),
            enforce_rate_limit=False,
        )
        with self.assertRaisesRegex(EvidenceArtifactError, "supplied together"):
            adapter.search(
                PubMedSearchRequest(query="prostate cancer"),
                task_id="unit-missing-store",
            )

    def test_zero_hit_search_does_not_call_esummary(self) -> None:
        client = _FakeClient([_FakeResponse(200, _esearch([], count=0))])
        manifest = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=client,
            enforce_rate_limit=False,
        ).search(PubMedSearchRequest(query='"impossible fixture"[Title]'))
        self.assertEqual(manifest.status, EvidenceManifestStatus.COMPLETE)
        self.assertFalse(manifest.records)
        self.assertEqual(len(client.calls), 1)

    def test_missing_summary_record_is_partial_not_silently_complete(self) -> None:
        client = _FakeClient(
            [
                _FakeResponse(200, _esearch(["111", "222"])),
                _FakeResponse(200, _esummary(["111"])),
            ]
        )
        manifest = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=client,
            enforce_rate_limit=False,
        ).search(PubMedSearchRequest(query="prostate cancer", retmax=2))
        self.assertEqual(manifest.status, EvidenceManifestStatus.PARTIAL)
        self.assertIn(
            "MISSING_ESUMMARY_RECORDS",
            {item.code for item in manifest.validation_results},
        )

    def test_retry_count_is_preserved(self) -> None:
        client = _FakeClient(
            [
                _FakeResponse(503, {}),
                _FakeResponse(200, _esearch(["111"])),
                _FakeResponse(200, _esummary(["111"])),
            ]
        )
        manifest = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=client,
            enforce_rate_limit=False,
        ).search(PubMedSearchRequest(query="prostate cancer", retmax=1))
        self.assertEqual(manifest.request_count, 3)
        self.assertEqual(manifest.status, EvidenceManifestStatus.COMPLETE)

    def test_non_retryable_error_fails_closed(self) -> None:
        client = _FakeClient([_FakeResponse(400, {})])
        with self.assertRaisesRegex(EvidenceTransportError, "HTTP 400"):
            PubMedEUtilitiesAdapter(
                email="researcher@example.org",
                client=client,
                enforce_rate_limit=False,
            ).search(PubMedSearchRequest(query="bad query"))

    def test_manifest_never_contains_contact_email_or_api_key(self) -> None:
        secret_key = "fixture-secret-key"
        manifest = PubMedEUtilitiesAdapter(
            email="private.researcher@example.org",
            api_key=secret_key,
            client=_FakeClient([_FakeResponse(200, _esearch([], count=0))]),
            enforce_rate_limit=False,
        ).search(PubMedSearchRequest(query="prostate cancer"))
        serialized = str(manifest.to_dict())
        self.assertNotIn("private.researcher@example.org", serialized)
        self.assertNotIn(secret_key, serialized)
        self.assertTrue(manifest.api_key_used)

    def test_manifest_matches_top_level_schema_contract(self) -> None:
        manifest = PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=_FakeClient([_FakeResponse(200, _esearch([], count=0))]),
            enforce_rate_limit=False,
        ).search(PubMedSearchRequest(query="prostate cancer"))
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "evidence_search_manifest.schema.json").read_text(
                encoding="utf-8"
            )
        )
        payload = manifest.to_dict()
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema).validate(payload)
        self.assertEqual(set(payload), set(schema["required"]))
        self.assertEqual(payload["schema_version"], "1.1.0")
        self.assertIn(payload["status"], schema["properties"]["status"]["enum"])


if __name__ == "__main__":
    unittest.main()
