from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from jsonschema import Draft202012Validator

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactError,
    EvidenceArtifactIntegrityError,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.citation_models import (
    CitationFieldStatus,
    CitationVerificationStatus,
)
from pca_research_agent.evidence.citations import (
    CitationVerificationError,
    PubMedCitationVerifier,
    _parse_pubmed_efetch_xml,
)
from pca_research_agent.evidence.models import (
    EvidenceSearchManifest,
    PubMedSearchRequest,
)
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        *,
        payload: object | None = None,
        content: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.content = content

    def json(self) -> object:
        if self._payload is None:
            raise ValueError("No JSON fixture")
        return self._payload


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


def _esearch(pmid: str) -> dict[str, object]:
    return {
        "header": {"type": "esearch", "version": "0.3"},
        "esearchresult": {
            "count": "1",
            "retmax": "1",
            "retstart": "0",
            "idlist": [pmid],
            "querytranslation": '"prostatic neoplasms"[MeSH Terms]',
        },
    }


def _esummary(
    pmid: str,
    *,
    title: str = "The role of AR in prostate cancer.",
    doi: str | None = "10.1000/ABC.1",
    pmcid: str | None = "PMC111",
) -> dict[str, object]:
    articleids = [{"idtype": "pubmed", "value": pmid}]
    if doi is not None:
        articleids.append({"idtype": "doi", "value": doi})
    if pmcid is not None:
        articleids.append({"idtype": "pmc", "value": pmcid})
    return {
        "header": {"type": "esummary", "version": "0.3"},
        "result": {
            "uids": [pmid],
            pmid: {
                "uid": pmid,
                "pubdate": "2026",
                "source": "Cancer Research",
                "fulljournalname": "Cancer Research",
                "authors": [{"name": "Example A"}],
                "title": title,
                "pubtype": ["Journal Article"],
                "articleids": articleids,
            },
        },
    }


def _efetch_xml(
    pmid: str,
    *,
    title: str = "The role of AR in prostate cancer",
    doi_values: tuple[str, ...] = ("https://doi.org/10.1000/abc.1",),
    pmcid_values: tuple[str, ...] = ("pmc111",),
    publication_types: tuple[str, ...] = ("Journal Article",),
    correction_references: tuple[tuple[str, str | None, str | None], ...] = (),
    include_article: bool = True,
) -> bytes:
    root = ET.Element("PubmedArticleSet")
    if include_article:
        article = ET.SubElement(root, "PubmedArticle")
        citation = ET.SubElement(article, "MedlineCitation")
        ET.SubElement(citation, "PMID").text = pmid
        article_node = ET.SubElement(citation, "Article")
        ET.SubElement(article_node, "ArticleTitle").text = title
        publication_type_list = ET.SubElement(article_node, "PublicationTypeList")
        for value in publication_types:
            ET.SubElement(publication_type_list, "PublicationType").text = value
        if correction_references:
            corrections = ET.SubElement(citation, "CommentsCorrectionsList")
            for ref_type, reference_pmid, note in correction_references:
                correction = ET.SubElement(
                    corrections,
                    "CommentsCorrections",
                    RefType=ref_type,
                )
                if reference_pmid is not None:
                    ET.SubElement(correction, "PMID").text = reference_pmid
                if note is not None:
                    ET.SubElement(correction, "Note").text = note
        pubmed_data = ET.SubElement(article, "PubmedData")
        id_list = ET.SubElement(pubmed_data, "ArticleIdList")
        ET.SubElement(id_list, "ArticleId", IdType="pubmed").text = pmid
        for value in doi_values:
            ET.SubElement(id_list, "ArticleId", IdType="doi").text = value
        for value in pmcid_values:
            ET.SubElement(id_list, "ArticleId", IdType="pmc").text = value
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _persist_search(
    store: EvidenceArtifactStore,
    *,
    task_id: str,
    pmid: str = "111",
    title: str = "The role of AR in prostate cancer.",
    doi: str | None = "10.1000/ABC.1",
    pmcid: str | None = "PMC111",
) -> object:
    return PubMedEUtilitiesAdapter(
        email="private.researcher@example.org",
        api_key="fixture-secret-key",
        client=_FakeClient(
            [
                _FakeResponse(200, payload=_esearch(pmid)),
                _FakeResponse(
                    200,
                    payload=_esummary(
                        pmid,
                        title=title,
                        doi=doi,
                        pmcid=pmcid,
                    ),
                ),
            ]
        ),
        enforce_rate_limit=False,
    ).search(
        PubMedSearchRequest(query="prostate cancer", retmax=1),
        artifact_store=store,
        task_id=task_id,
    )


class CitationVerificationTests(unittest.TestCase):
    def test_manifest_loader_rejects_string_boolean(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(store, task_id="citation-loader-types")
            payload = evidence.to_dict()
            payload["api_key_used"] = "false"
            with self.assertRaisesRegex(ValueError, "Invalid EvidenceSearchManifest"):
                EvidenceSearchManifest.from_dict(payload)

    def test_zero_hit_search_does_not_fabricate_efetch_source(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = PubMedEUtilitiesAdapter(
                email="researcher@example.org",
                client=_FakeClient(
                    [
                        _FakeResponse(
                            200,
                            payload={
                                "header": {"type": "esearch", "version": "0.3"},
                                "esearchresult": {
                                    "count": "0",
                                    "retmax": "0",
                                    "retstart": "0",
                                    "idlist": [],
                                    "querytranslation": "",
                                },
                            },
                        )
                    ]
                ),
                enforce_rate_limit=False,
            ).search(
                PubMedSearchRequest(query='"impossible fixture"[Title]'),
                artifact_store=store,
                task_id="citation-zero-hit",
            )
            transport_client = _FakeClient([])
            with self.assertRaisesRegex(
                CitationVerificationError,
                "at least one PubMed record",
            ):
                PubMedCitationVerifier(
                    PubMedEUtilitiesAdapter(
                        email="researcher@example.org",
                        client=transport_client,
                        enforce_rate_limit=False,
                    )
                ).verify(evidence, artifact_store=store)
            self.assertFalse(transport_client.calls)

    def test_verified_citation_is_persisted_and_relevance_eligible(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(store, task_id="citation-verified")
            loaded = store.load_evidence_manifest(
                task_id="citation-verified",
                manifest_id=evidence.manifest_id,
            )
            self.assertEqual(loaded.to_dict(), evidence.to_dict())

            xml = _efetch_xml("111")
            verifier = PubMedCitationVerifier(
                PubMedEUtilitiesAdapter(
                    email="private.researcher@example.org",
                    api_key="fixture-secret-key",
                    client=_FakeClient([_FakeResponse(200, content=xml)]),
                    enforce_rate_limit=False,
                )
            )
            result = verifier.verify(loaded, artifact_store=store)

            self.assertEqual(result.status, CitationVerificationStatus.VERIFIED)
            self.assertTrue(result.can_proceed_to_relevance_screening)
            self.assertFalse(result.can_enter_claim_ledger)
            self.assertEqual(result.verified_count, 1)
            self.assertEqual(result.incomplete_count, 0)
            self.assertEqual(result.conflict_count, 0)
            self.assertTrue(result.records[0].can_cite)
            self.assertEqual(
                {check.status for check in result.records[0].checks},
                {CitationFieldStatus.MATCH},
            )
            self.assertEqual(
                store.verify_citation(result),
                (
                    "CITATION_SOURCE_FILE_MATCHES_MANIFEST",
                    "CITATION_ARTIFACT_INDEX_MATCHES_MANIFEST",
                    "PERSISTED_CITATION_MANIFEST_MATCHES_RETURN_VALUE",
                ),
            )

            schema = json.loads(
                (PROJECT_ROOT / "schemas" / "citation_verification_manifest.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            Draft202012Validator.check_schema(schema)
            Draft202012Validator(schema).validate(result.to_dict())
            all_content = b"".join(
                path.read_bytes() for path in store.root.rglob("*") if path.is_file()
            )
            self.assertNotIn(b"private.researcher@example.org", all_content)
            self.assertNotIn(b"fixture-secret-key", all_content)

    def test_title_conflict_blocks_claim_ledger(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(store, task_id="citation-conflict")
            result = PubMedCitationVerifier(
                PubMedEUtilitiesAdapter(
                    email="researcher@example.org",
                    client=_FakeClient(
                        [
                            _FakeResponse(
                                200,
                                content=_efetch_xml(
                                    "111",
                                    title="A different prostate cancer title",
                                ),
                            )
                        ]
                    ),
                    enforce_rate_limit=False,
                )
            ).verify(evidence, artifact_store=store)
            self.assertEqual(result.status, CitationVerificationStatus.CONFLICT)
            self.assertFalse(result.can_proceed_to_relevance_screening)
            self.assertFalse(result.can_enter_claim_ledger)
            title_check = next(
                check for check in result.records[0].checks if check.field == "title"
            )
            self.assertEqual(title_check.status, CitationFieldStatus.CONFLICT)

    def test_one_sided_optional_identifier_is_incomplete(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(
                store,
                task_id="citation-incomplete",
                doi=None,
                pmcid=None,
            )
            result = PubMedCitationVerifier(
                PubMedEUtilitiesAdapter(
                    email="researcher@example.org",
                    client=_FakeClient([_FakeResponse(200, content=_efetch_xml("111"))]),
                    enforce_rate_limit=False,
                )
            ).verify(evidence, artifact_store=store)
            self.assertEqual(result.status, CitationVerificationStatus.INCOMPLETE)
            self.assertFalse(result.can_proceed_to_relevance_screening)
            self.assertFalse(result.can_enter_claim_ledger)
            self.assertEqual(result.incomplete_count, 1)

    def test_both_optional_identifiers_absent_can_still_verify(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(
                store,
                task_id="citation-no-optional-ids",
                doi=None,
                pmcid=None,
            )
            result = PubMedCitationVerifier(
                PubMedEUtilitiesAdapter(
                    email="researcher@example.org",
                    client=_FakeClient(
                        [
                            _FakeResponse(
                                200,
                                content=_efetch_xml(
                                    "111",
                                    doi_values=(),
                                    pmcid_values=(),
                                ),
                            )
                        ]
                    ),
                    enforce_rate_limit=False,
                )
            ).verify(evidence, artifact_store=store)
            self.assertEqual(result.status, CitationVerificationStatus.VERIFIED)
            optional_checks = [
                check for check in result.records[0].checks if check.field in {"doi", "pmcid"}
            ]
            self.assertEqual(
                {check.status for check in optional_checks},
                {CitationFieldStatus.NOT_APPLICABLE},
            )

    def test_missing_efetch_record_is_incomplete(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(store, task_id="citation-missing")
            result = PubMedCitationVerifier(
                PubMedEUtilitiesAdapter(
                    email="researcher@example.org",
                    client=_FakeClient(
                        [
                            _FakeResponse(
                                200,
                                content=_efetch_xml("111", include_article=False),
                            )
                        ]
                    ),
                    enforce_rate_limit=False,
                )
            ).verify(evidence, artifact_store=store)
            self.assertEqual(result.status, CitationVerificationStatus.INCOMPLETE)
            self.assertIn(
                "did not return",
                result.records[0].messages[0],
            )

    def test_distinct_duplicate_source_doi_is_conflict(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(store, task_id="citation-duplicate-doi")
            result = PubMedCitationVerifier(
                PubMedEUtilitiesAdapter(
                    email="researcher@example.org",
                    client=_FakeClient(
                        [
                            _FakeResponse(
                                200,
                                content=_efetch_xml(
                                    "111",
                                    doi_values=("10.1000/abc.1", "10.1000/other"),
                                ),
                            )
                        ]
                    ),
                    enforce_rate_limit=False,
                )
            ).verify(evidence, artifact_store=store)
            self.assertEqual(result.status, CitationVerificationStatus.CONFLICT)
            self.assertTrue(any("multiple distinct DOI" in message for message in result.warnings))

    def test_entity_declaration_is_rejected(self) -> None:
        malicious = (
            b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY y "z">]>'
            b"<PubmedArticleSet>&y;</PubmedArticleSet>"
        )
        with self.assertRaisesRegex(CitationVerificationError, "entity declaration"):
            _parse_pubmed_efetch_xml(malicious)

    def test_credential_element_is_rejected_without_citation_bundle(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(store, task_id="citation-credential-field")
            xml = _efetch_xml("111").replace(
                b"</PubmedArticleSet>",
                b"<email>private.researcher@example.org</email></PubmedArticleSet>",
            )
            with self.assertRaisesRegex(EvidenceArtifactError, "credential"):
                PubMedCitationVerifier(
                    PubMedEUtilitiesAdapter(
                        email="private.researcher@example.org",
                        client=_FakeClient([_FakeResponse(200, content=xml)]),
                        enforce_rate_limit=False,
                    )
                ).verify(evidence, artifact_store=store)
            self.assertFalse(
                any(path.name == "citation_verification" for path in store.root.rglob("*"))
            )

    def test_citation_artifact_tampering_is_detected(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            evidence = _persist_search(store, task_id="citation-tamper")
            result = PubMedCitationVerifier(
                PubMedEUtilitiesAdapter(
                    email="researcher@example.org",
                    client=_FakeClient([_FakeResponse(200, content=_efetch_xml("111"))]),
                    enforce_rate_limit=False,
                )
            ).verify(evidence, artifact_store=store)
            assert result.source_artifact is not None
            source_path = store.root / result.source_artifact.relative_path
            source_path.write_bytes(b"<PubmedArticleSet />")
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "byte size mismatch|SHA-256 mismatch",
            ):
                store.verify_citation(result)


if __name__ == "__main__":
    unittest.main()
