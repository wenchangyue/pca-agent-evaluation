"""PubMed search through the official NCBI E-utilities API."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactError,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.models import (
    EvidenceManifestStatus,
    EvidenceSearchManifest,
    EvidenceValidationResult,
    EvidenceValidationSeverity,
    PubMedRecord,
    PubMedSearchRequest,
    QuestionBoundPubMedSearchRequest,
)
from pca_research_agent.evidence.provenance import (
    PUBMED_SEARCH_CAPABILITY,
    compile_evidence_execution_provenance,
    pubmed_search_execution_request,
)

EUTILITIES_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PMC_ID_CONVERTER_URL = (
    "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
)
PMC_OA_SERVICE_URL = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
TOOL_NAME = "prostate_cancer_research_agent"
MAX_EFETCH_BYTES = 20_000_000
SENSITIVE_QUERY_PARAMETER_PATTERN = re.compile(r'(?i)(^|[?&])(email|api_key)=([^&\s"]+)')


class _SensitiveQueryParameterFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _redact_sensitive_query_parameters(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


def _redact_sensitive_query_parameters(message: str) -> str:
    return SENSITIVE_QUERY_PARAMETER_PATTERN.sub(
        lambda match: f"{match.group(1)}{match.group(2)}=[REDACTED]",
        message,
    )


def _install_http_logging_redaction() -> None:
    for logger_name in ("httpx", "httpcore"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(max(logger.level, logging.WARNING))
        if not any(isinstance(item, _SensitiveQueryParameterFilter) for item in logger.filters):
            logger.addFilter(_SensitiveQueryParameterFilter())


_install_http_logging_redaction()


class EvidenceConfigurationError(ValueError):
    """Raised when required NCBI runtime configuration is missing."""


class EvidenceTransportError(RuntimeError):
    """Raised when NCBI cannot return a valid response after retries."""


class _HTTPResponse(Protocol):
    status_code: int
    content: bytes

    def json(self) -> Any:
        """Decode the response body."""


class _HTTPClient(Protocol):
    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any],
        timeout: float,
    ) -> _HTTPResponse:
        """Perform one HTTPS GET."""


class PubMedEUtilitiesAdapter:
    """Search PubMed IDs and retrieve normalized ESummary metadata."""

    def __init__(
        self,
        *,
        email: str | None = None,
        api_key: str | None = None,
        client: _HTTPClient | None = None,
        timeout_seconds: float = 20.0,
        max_attempts: int = 3,
        enforce_rate_limit: bool = True,
    ) -> None:
        self._email = email or os.getenv("NCBI_EMAIL", "")
        self._api_key = api_key or os.getenv("NCBI_API_KEY", "")
        self._client = client
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._enforce_rate_limit = enforce_rate_limit
        self._last_request_at: float | None = None
        if (
            not self._email
            or "@" not in self._email
            or any(character.isspace() for character in self._email)
        ):
            raise EvidenceConfigurationError(
                "Set NCBI_EMAIL to a valid contact email before using E-utilities"
            )
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    @property
    def api_key_used(self) -> bool:
        return bool(self._api_key)

    @property
    def contact_email_supplied(self) -> bool:
        return True

    @property
    def injected_client(self) -> _HTTPClient | None:
        """Expose the injected transport identity without exposing credentials."""

        return self._client

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    @property
    def enforce_rate_limit(self) -> bool:
        return self._enforce_rate_limit

    def search(
        self,
        request: PubMedSearchRequest | QuestionBoundPubMedSearchRequest,
        *,
        artifact_store: EvidenceArtifactStore | None = None,
        task_id: str | None = None,
        coordinator_binding: Mapping[str, Any] | None = None,
    ) -> EvidenceSearchManifest:
        if (artifact_store is None) != (task_id is None):
            raise EvidenceArtifactError("artifact_store and task_id must be supplied together")
        if artifact_store is not None and task_id is not None:
            artifact_store.validate_task_id(task_id)
        execution_provenance = None
        if isinstance(request, QuestionBoundPubMedSearchRequest):
            if artifact_store is None or task_id is None:
                raise EvidenceArtifactError(
                    "Question-bound PubMed search requires artifact_store and task_id"
                )
            execution_request = pubmed_search_execution_request(
                task_id=task_id,
                request=request,
            )
            execution_provenance = compile_evidence_execution_provenance(
                runs_root=artifact_store.root,
                task_id=task_id,
                source_decomposition_bundle_id=(
                    request.source_decomposition_bundle_id
                ),
                research_question_graph_id=request.research_question_graph_id,
                research_question_node_id=request.research_question_node_id,
                capability_id=PUBMED_SEARCH_CAPABILITY[0],
                capability_version=PUBMED_SEARCH_CAPABILITY[1],
                execution_request=execution_request,
                capability_registry=artifact_store.capability_registry,
                coordinator_binding=coordinator_binding,
            )
        elif coordinator_binding is not None:
            raise EvidenceArtifactError(
                "Coordinator-bound PubMed search requires a question-bound request"
            )

        owned_client = self._client is None
        client: _HTTPClient = self._client or httpx.Client(
            headers={"User-Agent": f"{TOOL_NAME}/0.1"},
            follow_redirects=True,
        )
        raw_payloads: list[tuple[str, Mapping[str, Any]]] = []
        request_count = 0
        try:
            search_payload, attempts = self._get_json(
                client,
                f"{EUTILITIES_BASE_URL}/esearch.fcgi",
                {
                    "db": "pubmed",
                    "term": request.query,
                    "retmode": "json",
                    "retmax": request.retmax,
                    "sort": request.sort,
                    **self._identity_parameters(),
                },
            )
            request_count += attempts
            raw_payloads.append(("esearch", search_payload))
            total_count, pmids, query_translation = _parse_esearch(search_payload)

            summary_payload: Mapping[str, Any] | None = None
            if pmids:
                summary_payload, attempts = self._get_json(
                    client,
                    f"{EUTILITIES_BASE_URL}/esummary.fcgi",
                    {
                        "db": "pubmed",
                        "id": ",".join(pmids),
                        "retmode": "json",
                        "version": "2.0",
                        **self._identity_parameters(),
                    },
                )
                request_count += attempts
                raw_payloads.append(("esummary", summary_payload))
            records = _parse_esummary(summary_payload, pmids)
        finally:
            if owned_client and isinstance(client, httpx.Client):
                client.close()

        validation = _validate_manifest(total_count, pmids, records)
        has_error = any(item.severity is EvidenceValidationSeverity.ERROR for item in validation)
        has_warning = any(
            item.severity is EvidenceValidationSeverity.WARNING for item in validation
        )
        if has_error:
            status = EvidenceManifestStatus.INVALID
        elif has_warning:
            status = EvidenceManifestStatus.PARTIAL
        else:
            status = EvidenceManifestStatus.COMPLETE
        retrieved_at = self._retrieval_timestamp()
        raw_hashes = tuple(_payload_sha256(payload) for _, payload in raw_payloads)
        if execution_provenance is not None and execution_provenance.schema_version == "2.0.0":
            manifest_identity = {
                "task_id": task_id,
                "evidence_network_attempt_id": (
                    execution_provenance.evidence_network_attempt_id
                ),
                "generation": execution_provenance.generation,
                "operation_kind": "SEARCH",
                "execution_request_sha256": (
                    execution_provenance.execution_request_sha256
                ),
            }
        else:
            manifest_identity = {
                "query": request.query,
                "sort": request.sort,
                "retmax": request.retmax,
                "retrieved_at": retrieved_at,
                "pmids": [record.pmid for record in records],
                "raw_hashes": raw_hashes,
            }
            if execution_provenance is not None:
                manifest_identity["execution_request_sha256"] = (
                    execution_provenance.execution_request_sha256
                )
        manifest_key = json.dumps(manifest_identity, sort_keys=True)
        manifest = EvidenceSearchManifest(
            schema_version=(
                "3.0.0"
                if execution_provenance is not None
                and execution_provenance.schema_version == "2.0.0"
                else "2.0.0"
                if execution_provenance is not None
                else "1.1.0"
            ),
            manifest_id=(f"evidence_{hashlib.sha256(manifest_key.encode()).hexdigest()[:16]}"),
            source="PubMed",
            source_url="https://pubmed.ncbi.nlm.nih.gov/",
            query=request.query,
            query_translation=query_translation,
            sort=request.sort,
            requested_retmax=request.retmax,
            total_count=total_count,
            returned_count=len(records),
            records=records,
            retrieved_at_utc=retrieved_at,
            tool_name=TOOL_NAME,
            api_key_used=bool(self._api_key),
            contact_email_supplied=True,
            request_count=request_count,
            raw_response_sha256=raw_hashes,
            task_id=None,
            artifact_index_relative_path=None,
            raw_response_artifacts=(),
            validation_results=validation,
            status=status,
            warnings=tuple(
                item.message
                for item in validation
                if item.severity is EvidenceValidationSeverity.WARNING
            ),
            execution_provenance=execution_provenance,
        )
        if artifact_store is not None and task_id is not None:
            return artifact_store.persist_pubmed_execution(
                task_id=task_id,
                manifest=manifest,
                raw_payloads=tuple(raw_payloads),
                forbidden_values=(self._email, self._api_key),
            )
        return manifest

    def _retrieval_timestamp(self) -> str:
        """Live default; task-journal adapters use their verified receipt time."""
        return datetime.now(UTC).isoformat()

    def fetch_pubmed_xml(
        self,
        pmids: Sequence[str],
    ) -> tuple[bytes, int]:
        normalized_pmids = tuple(str(pmid).strip() for pmid in pmids)
        if not 1 <= len(normalized_pmids) <= 100:
            raise ValueError("EFetch requires between 1 and 100 PMIDs")
        if any(not pmid.isdigit() for pmid in normalized_pmids):
            raise ValueError("EFetch PMIDs must be numeric")
        if len(normalized_pmids) != len(set(normalized_pmids)):
            raise ValueError("EFetch PMIDs must not contain duplicates")

        owned_client = self._client is None
        client: _HTTPClient = self._client or httpx.Client(
            headers={"User-Agent": f"{TOOL_NAME}/0.2"},
            follow_redirects=True,
        )
        try:
            return self._get_bytes(
                client,
                f"{EUTILITIES_BASE_URL}/efetch.fcgi",
                {
                    "db": "pubmed",
                    "id": ",".join(normalized_pmids),
                    "retmode": "xml",
                    **self._identity_parameters(),
                },
            )
        finally:
            if owned_client and isinstance(client, httpx.Client):
                client.close()

    def resolve_pmc_ids(
        self,
        pmids: Sequence[str],
    ) -> tuple[Mapping[str, Any], int]:
        normalized_pmids = _validate_numeric_ids(
            pmids,
            label="PMC ID Converter PMIDs",
            maximum=20,
        )
        owned_client = self._client is None
        client: _HTTPClient = self._client or httpx.Client(
            headers={"User-Agent": f"{TOOL_NAME}/0.3"},
            follow_redirects=True,
        )
        try:
            return self._get_json(
                client,
                PMC_ID_CONVERTER_URL,
                {
                    "ids": ",".join(normalized_pmids),
                    "idtype": "pmid",
                    "format": "json",
                    "versions": "no",
                    **self._identity_parameters(),
                },
            )
        finally:
            if owned_client and isinstance(client, httpx.Client):
                client.close()

    def fetch_pmc_oa_status(self, pmcid: str) -> tuple[bytes, int]:
        normalized_pmcid = _validate_pmcid(pmcid)
        owned_client = self._client is None
        client: _HTTPClient = self._client or httpx.Client(
            headers={"User-Agent": f"{TOOL_NAME}/0.3"},
            follow_redirects=True,
        )
        try:
            return self._get_bytes(
                client,
                PMC_OA_SERVICE_URL,
                {"id": normalized_pmcid},
            )
        finally:
            if owned_client and isinstance(client, httpx.Client):
                client.close()

    def fetch_pmc_full_text_xml(self, pmcid: str) -> tuple[bytes, int]:
        normalized_pmcid = _validate_pmcid(pmcid)
        owned_client = self._client is None
        client: _HTTPClient = self._client or httpx.Client(
            headers={"User-Agent": f"{TOOL_NAME}/0.3"},
            follow_redirects=True,
        )
        try:
            return self._get_bytes(
                client,
                f"{EUTILITIES_BASE_URL}/efetch.fcgi",
                {
                    "db": "pmc",
                    "id": normalized_pmcid.removeprefix("PMC"),
                    "retmode": "xml",
                    **self._identity_parameters(),
                },
            )
        finally:
            if owned_client and isinstance(client, httpx.Client):
                client.close()

    def _get_json(
        self,
        client: _HTTPClient,
        url: str,
        parameters: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], int]:
        last_error = "unknown transport error"
        for attempt in range(1, self._max_attempts + 1):
            self._wait_for_rate_limit()
            try:
                response = client.get(
                    url,
                    params=parameters,
                    timeout=self._timeout_seconds,
                )
                if response.status_code == 200:
                    payload = response.json()
                    if not isinstance(payload, Mapping):
                        raise EvidenceTransportError("NCBI response must contain a JSON object")
                    if payload.get("error"):
                        raise EvidenceTransportError(
                            f"NCBI returned an API error: {payload['error']}"
                        )
                    return payload, attempt
                last_error = f"HTTP {response.status_code}"
                if response.status_code not in {429, 500, 502, 503, 504}:
                    break
            except (httpx.HTTPError, ValueError, EvidenceTransportError) as error:
                last_error = str(error)
            if attempt < self._max_attempts and self._enforce_rate_limit:
                time.sleep(min(2 ** (attempt - 1), 4))
        raise EvidenceTransportError(
            f"NCBI request failed after {self._max_attempts} attempts: {last_error}"
        )

    def _get_bytes(
        self,
        client: _HTTPClient,
        url: str,
        parameters: Mapping[str, Any],
    ) -> tuple[bytes, int]:
        last_error = "unknown transport error"
        for attempt in range(1, self._max_attempts + 1):
            self._wait_for_rate_limit()
            try:
                response = client.get(
                    url,
                    params=parameters,
                    timeout=self._timeout_seconds,
                )
                if response.status_code == 200:
                    content = bytes(response.content)
                    if not content:
                        raise EvidenceTransportError("NCBI returned an empty response")
                    if len(content) > MAX_EFETCH_BYTES:
                        raise EvidenceTransportError(
                            "NCBI EFetch response exceeds the 20 MB safety limit"
                        )
                    return content, attempt
                last_error = f"HTTP {response.status_code}"
                if response.status_code not in {429, 500, 502, 503, 504}:
                    break
            except (httpx.HTTPError, ValueError, EvidenceTransportError) as error:
                last_error = str(error)
            if attempt < self._max_attempts and self._enforce_rate_limit:
                time.sleep(min(2 ** (attempt - 1), 4))
        raise EvidenceTransportError(
            f"NCBI request failed after {self._max_attempts} attempts: {last_error}"
        )

    def _credential_values(self) -> tuple[str, str]:
        return self._email, self._api_key

    def _identity_parameters(self) -> dict[str, str]:
        result = {"tool": TOOL_NAME, "email": self._email}
        if self._api_key:
            result["api_key"] = self._api_key
        return result

    def _wait_for_rate_limit(self) -> None:
        if not self._enforce_rate_limit:
            return
        interval = 0.11 if self._api_key else 0.34
        now = time.monotonic()
        if self._last_request_at is not None:
            remaining = interval - (now - self._last_request_at)
            if remaining > 0:
                time.sleep(remaining)
        self._last_request_at = time.monotonic()


def _parse_esearch(
    payload: Mapping[str, Any],
) -> tuple[int, tuple[str, ...], str]:
    result = payload.get("esearchresult")
    if not isinstance(result, Mapping):
        raise EvidenceTransportError("NCBI ESearch response lacks esearchresult")
    try:
        count = int(result["count"])
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceTransportError("NCBI ESearch count is missing or invalid") from error
    id_list = result.get("idlist", ())
    if not _is_sequence(id_list):
        raise EvidenceTransportError("NCBI ESearch idlist must be a list")
    pmids = tuple(str(item).strip() for item in id_list)
    if any(not pmid.isdigit() for pmid in pmids):
        raise EvidenceTransportError("NCBI ESearch returned a non-numeric PMID")
    if len(pmids) != len(set(pmids)):
        raise EvidenceTransportError("NCBI ESearch returned duplicate PMIDs")
    translation = str(result.get("querytranslation", "")).strip()
    return count, pmids, translation


def _validate_numeric_ids(
    values: Sequence[str],
    *,
    label: str,
    maximum: int,
) -> tuple[str, ...]:
    normalized = tuple(str(value).strip() for value in values)
    if not 1 <= len(normalized) <= maximum:
        raise ValueError(f"{label} requires between 1 and {maximum} IDs")
    if any(not value.isdigit() for value in normalized):
        raise ValueError(f"{label} must be numeric")
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{label} must not contain duplicates")
    return normalized


def _validate_pmcid(value: str) -> str:
    normalized = str(value).strip().upper()
    if not re.fullmatch(r"PMC[0-9]+", normalized):
        raise ValueError("PMCID must match PMC followed by digits")
    return normalized


def _parse_esummary(
    payload: Mapping[str, Any] | None,
    requested_pmids: tuple[str, ...],
) -> tuple[PubMedRecord, ...]:
    if payload is None:
        return ()
    result = payload.get("result")
    if not isinstance(result, Mapping):
        raise EvidenceTransportError("NCBI ESummary response lacks result")
    records: list[PubMedRecord] = []
    for pmid in requested_pmids:
        item = result.get(pmid)
        if not isinstance(item, Mapping):
            continue
        article_ids = item.get("articleids", ())
        doi = _article_id(article_ids, "doi")
        pmcid = _article_id(article_ids, "pmc")
        authors_raw = item.get("authors", ())
        authors = (
            tuple(
                str(author.get("name", "")).strip()
                for author in authors_raw
                if isinstance(author, Mapping) and str(author.get("name", "")).strip()
            )
            if _is_sequence(authors_raw)
            else ()
        )
        pubtypes_raw = item.get("pubtype", ())
        publication_types = (
            tuple(str(value).strip() for value in pubtypes_raw if str(value).strip())
            if _is_sequence(pubtypes_raw)
            else ()
        )
        records.append(
            PubMedRecord(
                pmid=pmid,
                title=str(item.get("title", "")).strip(),
                journal=str(item.get("fulljournalname") or item.get("source") or "").strip(),
                publication_date=str(item.get("pubdate") or item.get("epubdate") or "").strip(),
                authors=authors,
                doi=doi,
                pmcid=pmcid,
                publication_types=publication_types,
            )
        )
    return tuple(records)


def _article_id(value: Any, identifier_type: str) -> str | None:
    if not _is_sequence(value):
        return None
    for item in value:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("idtype", "")).casefold() == identifier_type.casefold():
            identifier = str(item.get("value", "")).strip()
            return identifier or None
    return None


def _validate_manifest(
    total_count: int,
    requested_pmids: tuple[str, ...],
    records: tuple[PubMedRecord, ...],
) -> tuple[EvidenceValidationResult, ...]:
    results: list[EvidenceValidationResult] = []
    if total_count < len(requested_pmids):
        results.append(
            EvidenceValidationResult(
                code="SEARCH_COUNT_INCONSISTENT",
                severity=EvidenceValidationSeverity.ERROR,
                message="ESearch total count is smaller than the returned PMID list.",
            )
        )
    else:
        results.append(
            EvidenceValidationResult(
                code="SEARCH_COUNT_VALID",
                severity=EvidenceValidationSeverity.PASS,
                message="ESearch count and returned PMID count are consistent.",
            )
        )
    record_ids = tuple(record.pmid for record in records)
    if len(record_ids) != len(set(record_ids)):
        results.append(
            EvidenceValidationResult(
                code="DUPLICATE_NORMALIZED_PMID",
                severity=EvidenceValidationSeverity.ERROR,
                message="Normalized PubMed records contain duplicate PMIDs.",
            )
        )
    missing = tuple(pmid for pmid in requested_pmids if pmid not in set(record_ids))
    if missing:
        results.append(
            EvidenceValidationResult(
                code="MISSING_ESUMMARY_RECORDS",
                severity=EvidenceValidationSeverity.WARNING,
                message=f"ESummary did not return {len(missing)} requested PMID record(s).",
            )
        )
    for record in records:
        if not record.pmid.isdigit():
            results.append(
                EvidenceValidationResult(
                    code="INVALID_PMID",
                    severity=EvidenceValidationSeverity.ERROR,
                    message="Normalized PMID is not numeric.",
                    pmid=record.pmid,
                )
            )
        if not record.title:
            results.append(
                EvidenceValidationResult(
                    code="MISSING_TITLE",
                    severity=EvidenceValidationSeverity.ERROR,
                    message="PubMed record has no title.",
                    pmid=record.pmid,
                )
            )
    if (
        not any(item.severity is EvidenceValidationSeverity.ERROR for item in results)
        and not missing
    ):
        results.append(
            EvidenceValidationResult(
                code="NORMALIZED_RECORDS_VALID",
                severity=EvidenceValidationSeverity.PASS,
                message="All requested PubMed summaries were normalized with numeric PMIDs and titles.",
            )
        )
    return tuple(results)


def _payload_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
