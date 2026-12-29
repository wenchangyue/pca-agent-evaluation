"""Small-slice access to the official cBioPortal public API."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

CBIOPORTAL_API_BASE = "https://www.cbioportal.org/api"
MAX_RESPONSE_BYTES = 5_000_000
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
GENE_SYMBOL_PATTERN = re.compile(r"^[A-Z0-9-]{1,30}$")


class CbioPortalTransportError(RuntimeError):
    """Raised when cBioPortal does not return a usable response."""


class CbioPortalDataError(ValueError):
    """Raised when a cBioPortal response violates the requested identity."""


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
        params: Mapping[str, Any] | None = None,
        timeout: float,
    ) -> _HTTPResponse:
        """Perform one HTTPS GET."""

    def post(
        self,
        url: str,
        *,
        json: Mapping[str, Any],
        timeout: float,
    ) -> _HTTPResponse:
        """Perform one HTTPS POST."""


@dataclass(frozen=True, slots=True)
class CbioPortalCall:
    label: str
    method: str
    endpoint: str
    request_parameters: Mapping[str, Any]
    response_payload: Mapping[str, Any] | Sequence[Any]
    attempts: int
    retrieved_at_utc: str


@dataclass(frozen=True, slots=True)
class CbioPortalCohortSlice:
    study: Mapping[str, Any]
    samples: tuple[Mapping[str, Any], ...]
    spop_gene: Mapping[str, Any]
    erg_gene: Mapping[str, Any]
    spop_mutations: tuple[Mapping[str, Any], ...]
    erg_structural_variants: tuple[Mapping[str, Any], ...]
    calls: tuple[CbioPortalCall, ...]


@dataclass(frozen=True, slots=True)
class CbioPortalSurvivalSlice:
    study: Mapping[str, Any]
    samples: tuple[Mapping[str, Any], ...]
    sequenced_sample_ids: tuple[str, ...]
    tp53_gene: Mapping[str, Any]
    erg_gene: Mapping[str, Any]
    tp53_mutations: tuple[Mapping[str, Any], ...]
    erg_structural_variants: tuple[Mapping[str, Any], ...]
    patient_clinical_data: tuple[Mapping[str, Any], ...]
    calls: tuple[CbioPortalCall, ...]


class CbioPortalAdapter:
    """Retrieve only the records required by one registered analysis."""

    def __init__(
        self,
        *,
        client: _HTTPClient | None = None,
        timeout_seconds: float = 20.0,
        max_attempts: int = 3,
        enforce_backoff: bool = True,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._client = client
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._enforce_backoff = enforce_backoff

    def fetch_spop_erg_slice(
        self,
        *,
        study_id: str,
        mutation_profile_id: str,
        structural_variant_profile_id: str,
        sequenced_sample_list_id: str,
        spop_symbol: str = "SPOP",
        erg_symbol: str = "ERG",
    ) -> CbioPortalCohortSlice:
        for value in (
            study_id,
            mutation_profile_id,
            structural_variant_profile_id,
            sequenced_sample_list_id,
        ):
            _validate_identifier(value)
        _validate_gene_symbol(spop_symbol)
        _validate_gene_symbol(erg_symbol)

        owned_client = self._client is None
        client: _HTTPClient = self._client or httpx.Client(
            headers={
                "Accept": "application/json",
                "User-Agent": "prostate_cancer_research_agent/0.1",
            },
            follow_redirects=True,
        )
        calls: list[CbioPortalCall] = []
        try:
            study = self._get(client, f"/studies/{study_id}", {}, "study", calls)
            samples = self._get(
                client,
                f"/studies/{study_id}/samples",
                {"projection": "DETAILED", "pageSize": 10_000},
                "samples",
                calls,
            )
            spop_gene = self._get(
                client,
                f"/genes/{spop_symbol}",
                {},
                "spop_gene",
                calls,
            )
            erg_gene = self._get(
                client,
                f"/genes/{erg_symbol}",
                {},
                "erg_gene",
                calls,
            )
            if not isinstance(spop_gene, Mapping) or not isinstance(erg_gene, Mapping):
                raise CbioPortalDataError("Gene endpoints must return JSON objects")
            spop_entrez = _required_positive_int(spop_gene, "entrezGeneId")
            erg_entrez = _required_positive_int(erg_gene, "entrezGeneId")
            spop_mutations = self._get(
                client,
                f"/molecular-profiles/{mutation_profile_id}/mutations",
                {
                    "sampleListId": sequenced_sample_list_id,
                    "entrezGeneId": spop_entrez,
                    "projection": "DETAILED",
                    "pageSize": 10_000,
                },
                "spop_mutations",
                calls,
            )
            erg_structural_variants = self._post(
                client,
                "/structural-variant/fetch",
                {
                    "molecularProfileIds": [structural_variant_profile_id],
                    "entrezGeneIds": [erg_entrez],
                },
                "erg_structural_variants",
                calls,
            )
        finally:
            if owned_client and isinstance(client, httpx.Client):
                client.close()

        if not isinstance(study, Mapping):
            raise CbioPortalDataError("Study endpoint must return a JSON object")
        return CbioPortalCohortSlice(
            study=study,
            samples=_object_tuple(samples, "samples"),
            spop_gene=spop_gene,
            erg_gene=erg_gene,
            spop_mutations=_object_tuple(spop_mutations, "spop_mutations"),
            erg_structural_variants=_object_tuple(
                erg_structural_variants,
                "erg_structural_variants",
            ),
            calls=tuple(calls),
        )

    def fetch_tp53_pfs_slice(
        self,
        *,
        study_id: str,
        mutation_profile_id: str,
        structural_variant_profile_id: str,
        sequenced_sample_list_id: str,
        tp53_symbol: str = "TP53",
        erg_symbol: str = "ERG",
        clinical_attribute_ids: tuple[str, ...] = (
            "PFS_MONTHS",
            "PFS_STATUS",
            "AGE",
            "PATH_T_STAGE",
        ),
    ) -> CbioPortalSurvivalSlice:
        """Fetch the minimal registered slice for one TP53–PFS workflow."""

        for value in (
            study_id,
            mutation_profile_id,
            structural_variant_profile_id,
            sequenced_sample_list_id,
            *clinical_attribute_ids,
        ):
            _validate_identifier(value)
        _validate_gene_symbol(tp53_symbol)
        _validate_gene_symbol(erg_symbol)

        owned_client = self._client is None
        client: _HTTPClient = self._client or httpx.Client(
            headers={
                "Accept": "application/json",
                "User-Agent": "prostate_cancer_research_agent/0.1",
            },
            follow_redirects=True,
        )
        calls: list[CbioPortalCall] = []
        try:
            study = self._get(client, f"/studies/{study_id}", {}, "study", calls)
            samples = self._get(
                client,
                f"/studies/{study_id}/samples",
                {"projection": "DETAILED", "pageSize": 10_000},
                "samples",
                calls,
            )
            sequenced_sample_ids = self._get(
                client,
                f"/sample-lists/{sequenced_sample_list_id}/sample-ids",
                {},
                "sequenced_sample_ids",
                calls,
            )
            tp53_gene = self._get(
                client,
                f"/genes/{tp53_symbol}",
                {},
                "tp53_gene",
                calls,
            )
            erg_gene = self._get(
                client,
                f"/genes/{erg_symbol}",
                {},
                "erg_gene",
                calls,
            )
            if not isinstance(tp53_gene, Mapping) or not isinstance(erg_gene, Mapping):
                raise CbioPortalDataError("Gene endpoints must return JSON objects")
            tp53_entrez = _required_positive_int(tp53_gene, "entrezGeneId")
            erg_entrez = _required_positive_int(erg_gene, "entrezGeneId")
            tp53_mutations = self._get(
                client,
                f"/molecular-profiles/{mutation_profile_id}/mutations",
                {
                    "sampleListId": sequenced_sample_list_id,
                    "entrezGeneId": tp53_entrez,
                    "projection": "DETAILED",
                    "pageSize": 10_000,
                },
                "tp53_mutations",
                calls,
            )
            erg_structural_variants = self._post(
                client,
                "/structural-variant/fetch",
                {
                    "molecularProfileIds": [structural_variant_profile_id],
                    "entrezGeneIds": [erg_entrez],
                },
                "erg_structural_variants",
                calls,
            )
            sample_rows = _object_tuple(samples, "samples")
            sequenced_ids = _string_tuple(
                sequenced_sample_ids,
                "sequenced_sample_ids",
            )
            sequenced_set = set(sequenced_ids)
            patient_ids = sorted(
                {
                    str(item.get("patientId", ""))
                    for item in sample_rows
                    if str(item.get("sampleId", "")) in sequenced_set
                }
            )
            if not patient_ids or any(not item for item in patient_ids):
                raise CbioPortalDataError(
                    "Could not map sequenced samples to patient identifiers"
                )
            patient_clinical_data = self._post(
                client,
                (
                    f"/studies/{study_id}/clinical-data/fetch"
                    "?clinicalDataType=PATIENT&projection=DETAILED"
                ),
                {
                    "ids": patient_ids,
                    "attributeIds": list(clinical_attribute_ids),
                },
                "patient_clinical_data",
                calls,
            )
        finally:
            if owned_client and isinstance(client, httpx.Client):
                client.close()

        if not isinstance(study, Mapping):
            raise CbioPortalDataError("Study endpoint must return a JSON object")
        return CbioPortalSurvivalSlice(
            study=study,
            samples=_object_tuple(samples, "samples"),
            sequenced_sample_ids=_string_tuple(
                sequenced_sample_ids,
                "sequenced_sample_ids",
            ),
            tp53_gene=tp53_gene,
            erg_gene=erg_gene,
            tp53_mutations=_object_tuple(tp53_mutations, "tp53_mutations"),
            erg_structural_variants=_object_tuple(
                erg_structural_variants,
                "erg_structural_variants",
            ),
            patient_clinical_data=_object_tuple(
                patient_clinical_data,
                "patient_clinical_data",
            ),
            calls=tuple(calls),
        )

    def _get(
        self,
        client: _HTTPClient,
        endpoint: str,
        parameters: Mapping[str, Any],
        label: str,
        calls: list[CbioPortalCall],
    ) -> Mapping[str, Any] | Sequence[Any]:
        payload, attempts = self._request(
            lambda: client.get(
                f"{CBIOPORTAL_API_BASE}{endpoint}",
                params=parameters or None,
                timeout=self._timeout_seconds,
            )
        )
        calls.append(
            CbioPortalCall(
                label=label,
                method="GET",
                endpoint=endpoint,
                request_parameters=dict(parameters),
                response_payload=payload,
                attempts=attempts,
                retrieved_at_utc=datetime.now(UTC).isoformat(),
            )
        )
        return payload

    def _post(
        self,
        client: _HTTPClient,
        endpoint: str,
        body: Mapping[str, Any],
        label: str,
        calls: list[CbioPortalCall],
    ) -> Mapping[str, Any] | Sequence[Any]:
        payload, attempts = self._request(
            lambda: client.post(
                f"{CBIOPORTAL_API_BASE}{endpoint}",
                json=body,
                timeout=self._timeout_seconds,
            )
        )
        calls.append(
            CbioPortalCall(
                label=label,
                method="POST",
                endpoint=endpoint,
                request_parameters=dict(body),
                response_payload=payload,
                attempts=attempts,
                retrieved_at_utc=datetime.now(UTC).isoformat(),
            )
        )
        return payload

    def _request(
        self,
        request: Any,
    ) -> tuple[Mapping[str, Any] | Sequence[Any], int]:
        last_error = "unknown transport error"
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = request()
                if len(response.content) > MAX_RESPONSE_BYTES:
                    raise CbioPortalTransportError(
                        f"cBioPortal response exceeds {MAX_RESPONSE_BYTES} bytes"
                    )
                if response.status_code == 200:
                    payload = response.json()
                    if not isinstance(payload, Mapping) and not _is_sequence(payload):
                        raise CbioPortalTransportError(
                            "cBioPortal response must be a JSON object or array"
                        )
                    return payload, attempt
                last_error = f"HTTP {response.status_code}"
                if response.status_code not in {429, 500, 502, 503, 504}:
                    break
            except (httpx.HTTPError, ValueError, CbioPortalTransportError) as error:
                last_error = str(error)
            if attempt < self._max_attempts and self._enforce_backoff:
                time.sleep(min(2 ** (attempt - 1), 4))
        raise CbioPortalTransportError(
            f"cBioPortal request failed after {self._max_attempts} attempts: {last_error}"
        )


def canonical_json_bytes(payload: Mapping[str, Any] | Sequence[Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _validate_identifier(value: str) -> None:
    if not IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid cBioPortal identifier: {value!r}")


def _validate_gene_symbol(value: str) -> None:
    if not GENE_SYMBOL_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid gene symbol: {value!r}")


def _required_positive_int(payload: Mapping[str, Any], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CbioPortalDataError(f"{field} must be a positive integer")
    return value


def _object_tuple(payload: Any, label: str) -> tuple[Mapping[str, Any], ...]:
    if not _is_sequence(payload):
        raise CbioPortalDataError(f"{label} endpoint must return a JSON array")
    result: list[Mapping[str, Any]] = []
    for item in payload:
        if not isinstance(item, Mapping):
            raise CbioPortalDataError(f"{label} must contain only JSON objects")
        result.append(item)
    return tuple(result)


def _string_tuple(payload: Any, label: str) -> tuple[str, ...]:
    if not _is_sequence(payload):
        raise CbioPortalDataError(f"{label} endpoint must return a JSON array")
    result = tuple(str(item).strip() for item in payload)
    if not result or any(not item for item in result):
        raise CbioPortalDataError(f"{label} must contain non-empty strings")
    return result


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
