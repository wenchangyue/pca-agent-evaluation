"""Runtime resolution of official appraisal-method materials without bundling them."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Protocol
from urllib.parse import urljoin, urlsplit

import httpx
import jsonschema
from pypdf import PdfReader

from pca_research_agent.evidence.artifacts import (
    SENSITIVE_FIELD_NAMES,
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.full_text import FullTextError, FullTextWorkflowStore
from pca_research_agent.evidence.method_registry import MethodRegistry
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventError,
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_FULL_TEXT_WORKFLOW_PATTERN = re.compile(r"^fulltext_[0-9a-f]{16}$")
_FULL_TEXT_RESULT_PATTERN = re.compile(r"^fulltext_result_[0-9a-f]{16}$")
_DOSSIER_WORKFLOW_PATTERN = re.compile(r"^dossier_[0-9a-f]{16}$")
_WORKFLOW_PATTERN = re.compile(r"^method_material_[0-9a-f]{16}$")
_RESOLUTION_PATTERN = re.compile(r"^method_material_result_[0-9a-f]{16}$")
_METHOD_ID_PATTERN = re.compile(r"^pca\.method\.[a-z0-9_]+$")
_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_HOST_PATTERN = re.compile(r"^[a-z0-9.-]+$")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_ALLOWED_PDF_RESPONSE_TYPES = frozenset(
    {"application/pdf", "application/octet-stream"}
)
_MAX_REDIRECTS = 5
_MAX_EXTRACTED_CHARACTERS = 2_000_000


class MethodMaterialError(RuntimeError):
    """Raised when official method material cannot be resolved safely."""


class MaterialBindingStatus(StrEnum):
    RUNTIME_FETCH_VERIFIED = "RUNTIME_FETCH_VERIFIED"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"


class MaterialResolutionStatus(StrEnum):
    VERIFIED_EXTERNAL_MATERIAL = "VERIFIED_EXTERNAL_MATERIAL"
    MATERIAL_BINDING_UNAVAILABLE = "MATERIAL_BINDING_UNAVAILABLE"


class MaterialBatchStatus(StrEnum):
    COMPLETE = "COMPLETE"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class MethodMaterialBinding:
    method_id: str
    method_version: str
    status: MaterialBindingStatus
    source_page_url: str
    download_url: str | None
    allowed_hosts: tuple[str, ...]
    media_type: str | None
    max_bytes: int | None
    max_pages: int | None
    extraction_strategy: str | None
    required_markers: tuple[str, ...]
    license: str
    redistribution_policy: str
    verified_on: str | None
    rationale: str


@dataclass(frozen=True, slots=True)
class DownloadedMethodMaterial:
    content: bytes
    final_host: str
    response_media_type: str
    request_attempts: int


@dataclass(frozen=True, slots=True)
class PDFInspection:
    page_count: int
    extracted_character_count: int
    normalized_text_sha256: str
    required_markers_verified: bool
    encrypted: bool
    javascript_present: bool


class MethodMaterialDownloadClient(Protocol):
    def download(
        self,
        binding: MethodMaterialBinding,
    ) -> DownloadedMethodMaterial: ...


class MethodMaterialInspector(Protocol):
    def inspect(
        self,
        content: bytes,
        *,
        max_pages: int,
        required_markers: tuple[str, ...],
    ) -> PDFInspection: ...


class MethodMaterialCatalog:
    """Load material bindings and require coverage of every active method."""

    def __init__(
        self,
        catalog_path: Path | None = None,
        *,
        method_registry: MethodRegistry | None = None,
    ) -> None:
        self._path = (
            catalog_path or locate_default_method_material_catalog()
        ).resolve()
        payload = _read_json_object(self._path)
        _validate_schema(payload, "method_material_catalog.schema.json")
        self._catalog_version, self._bindings = _parse_catalog(payload)
        active = {
            (item.method_id, item.version)
            for item in (method_registry or MethodRegistry()).descriptors()
        }
        if set(self._bindings) != active:
            missing = sorted(active - set(self._bindings))
            unknown = sorted(set(self._bindings) - active)
            raise MethodMaterialError(
                "Method Material Catalog coverage differs from active Method "
                f"Registry; missing={missing}, unknown={unknown}"
            )
        self._raw_sha256 = _sha256(self._path.read_bytes())
        self._canonical_sha256 = _sha256(_canonical_json_bytes(payload))
        aggregate = hashlib.sha256()
        aggregate.update(self._path.name.encode())
        aggregate.update(b"\0")
        aggregate.update(self._raw_sha256.encode())
        aggregate.update(b"\0")
        self._snapshot_sha256 = aggregate.hexdigest()
        self._payload = payload

    @property
    def catalog_version(self) -> str:
        return self._catalog_version

    @property
    def snapshot_sha256(self) -> str:
        return self._snapshot_sha256

    def binding(
        self,
        method_id: str,
        method_version: str,
    ) -> MethodMaterialBinding:
        try:
            return self._bindings[(method_id, method_version)]
        except KeyError as error:
            raise MethodMaterialError(
                f"No material binding for {method_id}@{method_version}"
            ) from error

    def snapshot_payload(
        self,
        *,
        snapshotted_at_utc: str,
    ) -> dict[str, Any]:
        try:
            snapshotted_at = datetime.fromisoformat(snapshotted_at_utc)
        except ValueError as error:
            raise MethodMaterialError(
                "Method Material snapshot time is invalid"
            ) from error
        if snapshotted_at.tzinfo is None:
            raise MethodMaterialError(
                "Method Material snapshot time must be timezone-aware"
            )
        return {
            "schema_version": "1.0.0",
            "catalog_version": self._catalog_version,
            "snapshot_sha256": self._snapshot_sha256,
            "snapshotted_at_utc": snapshotted_at.astimezone(UTC).isoformat(),
            "source_file": {
                "name": self._path.name,
                "sha256": self._raw_sha256,
                "canonical_payload_sha256": self._canonical_sha256,
                "payload": self._payload,
            },
        }


class HTTPMethodMaterialDownloadClient:
    """Stream one catalog-controlled method file through validated redirects."""

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        max_attempts: int = 3,
    ) -> None:
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(30.0),
            follow_redirects=False,
            headers={
                "User-Agent": (
                    "ProstateCancerResearchAgent/0.1 "
                    "(official-method-material-resolver)"
                ),
                "Accept": "application/pdf,application/octet-stream",
            },
        )
        self._sleeper = sleeper
        self._max_attempts = max_attempts

    def download(
        self,
        binding: MethodMaterialBinding,
    ) -> DownloadedMethodMaterial:
        if (
            binding.status is not MaterialBindingStatus.RUNTIME_FETCH_VERIFIED
            or binding.download_url is None
            or binding.media_type != "application/pdf"
            or binding.max_bytes is None
            or not binding.allowed_hosts
        ):
            raise MethodMaterialError(
                "Material binding is not ready for runtime fetch"
            )
        current_url = binding.download_url
        total_attempts = 0
        for redirect_count in range(_MAX_REDIRECTS + 1):
            _validate_download_url(current_url, binding.allowed_hosts)
            redirect_target: str | None = None
            for attempt in range(1, self._max_attempts + 1):
                total_attempts += 1
                try:
                    with self._client.stream("GET", current_url) as response:
                        if response.status_code in _REDIRECT_STATUSES:
                            location = response.headers.get("location", "")
                            if not location:
                                raise MethodMaterialError(
                                    "Method material redirect lacks Location"
                                )
                            redirect_target = urljoin(current_url, location)
                            _validate_download_url(
                                redirect_target,
                                binding.allowed_hosts,
                            )
                            break
                        if response.status_code in _RETRY_STATUSES:
                            if attempt == self._max_attempts:
                                raise MethodMaterialError(
                                    "Method material request exhausted retries "
                                    f"with HTTP {response.status_code}"
                                )
                            self._sleeper(
                                _retry_delay(response.headers, attempt)
                            )
                            continue
                        if response.status_code != 200:
                            raise MethodMaterialError(
                                "Method material request failed with HTTP "
                                f"{response.status_code}"
                            )
                        content_type = (
                            response.headers.get("content-type", "")
                            .split(";", 1)[0]
                            .strip()
                            .lower()
                        )
                        if content_type not in _ALLOWED_PDF_RESPONSE_TYPES:
                            raise MethodMaterialError(
                                "Method material response is not a PDF media type"
                            )
                        content_length = response.headers.get("content-length")
                        if content_length:
                            try:
                                declared_size = int(content_length)
                            except ValueError as error:
                                raise MethodMaterialError(
                                    "Method material Content-Length is invalid"
                                ) from error
                            if declared_size <= 0 or declared_size > binding.max_bytes:
                                raise MethodMaterialError(
                                    "Method material declared size exceeds limit"
                                )
                        content = bytearray()
                        for chunk in response.iter_bytes():
                            content.extend(chunk)
                            if len(content) > binding.max_bytes:
                                raise MethodMaterialError(
                                    "Method material streamed size exceeds limit"
                                )
                        if not content:
                            raise MethodMaterialError(
                                "Method material response is empty"
                            )
                        final_host = urlsplit(current_url).hostname or ""
                        return DownloadedMethodMaterial(
                            content=bytes(content),
                            final_host=final_host.lower(),
                            response_media_type=content_type,
                            request_attempts=total_attempts,
                        )
                except httpx.HTTPError as error:
                    if attempt == self._max_attempts:
                        raise MethodMaterialError(
                            "Method material network request failed"
                        ) from error
                    self._sleeper(float(attempt))
            if redirect_target is None:
                raise MethodMaterialError(
                    "Method material redirect handling ended unexpectedly"
                )
            if redirect_count == _MAX_REDIRECTS:
                raise MethodMaterialError(
                    "Method material exceeded redirect limit"
                )
            current_url = redirect_target
        raise MethodMaterialError("Method material download did not terminate")


class PDFMethodMaterialInspector:
    """Inspect PDF bytes without executing embedded actions or persisting text."""

    def inspect(
        self,
        content: bytes,
        *,
        max_pages: int,
        required_markers: tuple[str, ...],
    ) -> PDFInspection:
        if not content.startswith(b"%PDF-"):
            raise MethodMaterialError("Method material lacks a PDF signature")
        javascript_present = bool(
            b"/JavaScript" in content
            or re.search(rb"/JS(?:\s|/|<|>|\[|\()", content)
        )
        if javascript_present:
            raise MethodMaterialError(
                "Method material PDF contains JavaScript"
            )
        try:
            reader = PdfReader(io.BytesIO(content), strict=True)
        except Exception as error:
            raise MethodMaterialError(
                "Method material PDF cannot be parsed"
            ) from error
        if reader.is_encrypted:
            raise MethodMaterialError("Encrypted method material is rejected")
        page_count = len(reader.pages)
        if page_count < 1 or page_count > max_pages:
            raise MethodMaterialError(
                "Method material PDF page count is invalid"
            )
        extracted_pages: list[str] = []
        try:
            for page in reader.pages:
                extracted_pages.append(page.extract_text() or "")
        except Exception as error:
            raise MethodMaterialError(
                "Method material PDF text extraction failed"
            ) from error
        normalized_text = _normalize_whitespace("\n\f\n".join(extracted_pages))
        if (
            not normalized_text
            or len(normalized_text) > _MAX_EXTRACTED_CHARACTERS
        ):
            raise MethodMaterialError(
                "Method material extracted text is empty or exceeds limit"
            )
        normalized_markers = tuple(
            _normalize_whitespace(item) for item in required_markers
        )
        if (
            not normalized_markers
            or any(item not in normalized_text for item in normalized_markers)
        ):
            raise MethodMaterialError(
                "Method material version or license marker is missing"
            )
        return PDFInspection(
            page_count=page_count,
            extracted_character_count=len(normalized_text),
            normalized_text_sha256=_sha256(normalized_text.encode()),
            required_markers_verified=True,
            encrypted=False,
            javascript_present=False,
        )


class MethodMaterialCache:
    """Persist unmodified official files outside run Artifacts."""

    def __init__(self, root: Path) -> None:
        self._root = root.expanduser().resolve()

    def persist(
        self,
        *,
        method_id: str,
        method_version: str,
        content: bytes,
    ) -> str:
        if (
            not _METHOD_ID_PATTERN.fullmatch(method_id)
            or not _VERSION_PATTERN.fullmatch(method_version)
            or not content
        ):
            raise MethodMaterialError("Invalid method cache identity")
        digest = _sha256(content)
        relative = Path(method_id) / method_version / f"{digest}.pdf"
        target = (self._root / relative).resolve()
        if not target.is_relative_to(self._root):
            raise MethodMaterialError("Method cache path escapes cache root")
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(target.parent, 0o700)
        if target.exists():
            if (
                target.is_symlink()
                or not target.is_file()
                or target.read_bytes() != content
            ):
                raise MethodMaterialError(
                    "Existing method cache entry differs from expected bytes"
                )
            return relative.as_posix()
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{digest}.",
            dir=target.parent,
        )
        temporary = Path(temporary_name)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            if target.exists():
                if target.read_bytes() != content:
                    raise MethodMaterialError(
                        "Concurrent method cache entry differs"
                    )
            else:
                os.replace(temporary, target)
            os.chmod(target, 0o600)
        finally:
            if temporary.exists():
                temporary.unlink()
        if target.read_bytes() != content:
            raise MethodMaterialError("Method cache verification failed")
        return relative.as_posix()


class MethodMaterialWorkflowStore:
    """Persist metadata-only E2c0 stages and terminal bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "method_material_catalog_snapshot": (
            "method_material_catalog_snapshot.json"
        ),
        "method_material_resolution": "method_material_resolution.json",
    }

    def __init__(self, root: Path) -> None:
        self._root = root.expanduser().resolve()

    def write_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        payload: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        schema_name = {
            "method_material_catalog_snapshot": (
                "method_material_catalog_snapshot.schema.json"
            ),
            "method_material_resolution": (
                "method_material_resolution.schema.json"
            ),
        }.get(artifact_type)
        if schema_name is None:
            raise MethodMaterialError(
                f"Unsupported method-material stage: {artifact_type}"
            )
        _validate_schema(payload, schema_name)
        if artifact_type == "method_material_catalog_snapshot":
            _validate_catalog_snapshot(payload)
        else:
            _validate_resolution_semantics(payload)
        content = _canonical_json_bytes(payload)
        _reject_configured_credentials(content)
        target = (
            self._workflow_directory(task_id, workflow_id)
            / self._STAGE_FILENAMES[artifact_type]
        )
        _write_immutable(target, content)
        return self.reference(target, artifact_type=artifact_type)

    def load_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        try:
            filename = self._STAGE_FILENAMES[artifact_type]
        except KeyError as error:
            raise MethodMaterialError(
                f"Unsupported method-material stage: {artifact_type}"
            ) from error
        return _read_json_object(
            self._workflow_directory(task_id, workflow_id) / filename
        )

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "Method-material Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Method-material Artifact is empty"
            )
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )

    def verify_reference(
        self,
        reference: EvidenceArtifactReference,
    ) -> Path:
        target = self.resolve(reference.relative_path)
        if not target.is_file():
            raise EvidenceArtifactIntegrityError(
                f"Method-material Artifact is missing: {reference.relative_path}"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "Method-material Artifact integrity failed: "
                f"{reference.relative_path}"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Method-material Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Method-material Artifact path escapes run root"
            )
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_schema(manifest, "method_material_manifest.schema.json")
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        resolution_id = str(manifest["resolution_id"])
        final_directory = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / resolution_id
        )
        expected_index = (
            final_directory / "artifact_index.json"
        ).relative_to(self._root).as_posix()
        if manifest["artifact_index_relative_path"] != expected_index:
            raise MethodMaterialError(
                "Method-material Artifact index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_configured_credentials(content)
        manifest_path = final_directory / "method_material_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="method_material_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        indexed = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
            _reference_to_dict(manifest_reference),
        ]
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{resolution_id}",
            "task_id": task_id,
            "manifest_id": resolution_id,
            "created_at_utc": manifest["resolved_at_utc"],
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": indexed,
        }
        index_content = _canonical_json_bytes(index)
        _reject_configured_credentials(index_content)
        if final_directory.exists():
            self.verify_manifest(manifest)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{resolution_id}.",
                dir=final_directory.parent,
            )
        )
        os.chmod(staging, 0o700)
        try:
            _write_private(staging / manifest_path.name, content)
            _write_private(staging / "artifact_index.json", index_content)
            os.replace(staging, final_directory)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        try:
            self.verify_manifest(manifest)
        except Exception:
            if final_directory.exists():
                shutil.rmtree(final_directory)
            raise
        return manifest_reference

    def load_manifest(
        self,
        *,
        task_id: str,
        workflow_id: str,
        resolution_id: str,
    ) -> dict[str, Any]:
        if not _RESOLUTION_PATTERN.fullmatch(resolution_id):
            raise MethodMaterialError("Invalid method-material resolution_id")
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / resolution_id
            / "method_material_manifest.json"
        )
        manifest = _read_json_object(path)
        _validate_schema(manifest, "method_material_manifest.schema.json")
        _validate_manifest_semantics(manifest)
        if (
            manifest["task_id"] != task_id
            or manifest["workflow_id"] != workflow_id
            or manifest["resolution_id"] != resolution_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Method-material manifest identity differs from path"
            )
        self.verify_manifest(manifest)
        return manifest

    def verify_manifest(self, manifest: Mapping[str, Any]) -> None:
        _validate_schema(manifest, "method_material_manifest.schema.json")
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        workflow_root = self._workflow_directory(task_id, workflow_id)
        expected_source_path = (
            Path(task_id)
            / "workflows"
            / str(manifest["source_full_text_workflow_id"])
            / "final"
            / str(manifest["source_full_text_materialization_id"])
            / "full_text_method_manifest.json"
        ).as_posix()
        if manifest["source_artifacts"][0]["relative_path"] != expected_source_path:
            raise EvidenceArtifactIntegrityError(
                "Method-material source path differs from source identity"
            )
        expected_stage_paths = tuple(
            (
                Path(task_id)
                / "workflows"
                / workflow_id
                / self._STAGE_FILENAMES[artifact_type]
            ).as_posix()
            for artifact_type in (
                "method_material_catalog_snapshot",
                "method_material_resolution",
            )
        )
        if tuple(
            item["relative_path"] for item in manifest["stage_artifacts"]
        ) != expected_stage_paths:
            raise EvidenceArtifactIntegrityError(
                "Method-material stage paths differ from workflow identity"
            )
        references = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]
        for item in references:
            target = self.verify_reference(_reference_from_dict(item))
            if item in manifest["stage_artifacts"] and not target.is_relative_to(
                workflow_root
            ):
                raise EvidenceArtifactIntegrityError(
                    "Method-material stage is outside workflow"
                )
        catalog_snapshot = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="method_material_catalog_snapshot",
        )
        resolution = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="method_material_resolution",
        )
        _validate_schema(
            catalog_snapshot,
            "method_material_catalog_snapshot.schema.json",
        )
        _validate_catalog_snapshot(catalog_snapshot)
        _validate_schema(
            resolution,
            "method_material_resolution.schema.json",
        )
        _validate_resolution_semantics(resolution)
        if (
            catalog_snapshot["catalog_version"] != manifest["catalog_version"]
            or catalog_snapshot["snapshot_sha256"]
            != manifest["catalog_sha256"]
            or resolution["catalog_version"] != manifest["catalog_version"]
            or resolution["catalog_sha256"] != manifest["catalog_sha256"]
            or resolution["records"] != manifest["records"]
            or resolution["verified_material_count"]
            != manifest["verified_material_count"]
            or resolution["unavailable_material_count"]
            != manifest["unavailable_material_count"]
            or resolution["method_material_catalog_snapshot"]
            != manifest["stage_artifacts"][0]
        ):
            raise EvidenceArtifactIntegrityError(
                "Method-material stages differ from terminal manifest"
            )
        index = _read_json_object(
            self.resolve(str(manifest["artifact_index_relative_path"]))
        )
        if (
            index.get("task_id") != task_id
            or index.get("manifest_id") != manifest["resolution_id"]
            or index.get("credential_scan")
            != {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            }
        ):
            raise EvidenceArtifactIntegrityError(
                "Method-material Artifact index identity differs"
            )
        files = index.get("files")
        if (
            not isinstance(files, list)
            or files[:-1] != references
            or len(files) != len(references) + 1
        ):
            raise EvidenceArtifactIntegrityError(
                "Method-material Artifact index entries differ"
            )
        final_reference = _reference_from_dict(files[-1])
        if final_reference.artifact_type != "method_material_manifest":
            raise EvidenceArtifactIntegrityError(
                "Method-material final manifest entry is absent"
            )
        target = self.verify_reference(final_reference)
        if target.read_bytes() != _canonical_json_bytes(manifest):
            raise EvidenceArtifactIntegrityError(
                "Persisted method-material manifest differs"
            )

    def final_exists(
        self,
        *,
        task_id: str,
        workflow_id: str,
        resolution_id: str,
    ) -> bool:
        return (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / resolution_id
            / "method_material_manifest.json"
        ).is_file()

    def terminal_inventory(
        self,
        *,
        task_id: str,
    ) -> tuple[tuple[dict[str, Any], EvidenceArtifactReference], ...]:
        """Return verified E2c0 frontier terminals without creating state."""

        if (
            not _TASK_ID_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
        ):
            raise MethodMaterialError("Invalid method-material task identity")
        task_root = self._root / task_id
        if not task_root.exists():
            return ()
        if task_root.is_symlink() or not task_root.is_dir():
            raise MethodMaterialError("Method-material task root is unsafe")
        workflows_root = task_root / "workflows"
        if not workflows_root.exists():
            return ()
        if workflows_root.is_symlink() or not workflows_root.is_dir():
            raise MethodMaterialError("Method-material workflow root is unsafe")

        inventory: list[tuple[dict[str, Any], EvidenceArtifactReference]] = []
        verified_sources: set[tuple[str, str]] = set()
        try:
            workflow_entries = sorted(workflows_root.iterdir(), key=lambda item: item.name)
        except OSError as error:
            raise MethodMaterialError(
                "Method-material workflow inventory could not be read"
            ) from error
        for workflow_entry in workflow_entries:
            if workflow_entry.name.startswith("dossier_"):
                if (
                    not _DOSSIER_WORKFLOW_PATTERN.fullmatch(workflow_entry.name)
                    or workflow_entry.is_symlink()
                    or not workflow_entry.is_dir()
                ):
                    raise MethodMaterialError(
                        "E2c1 workflow inventory contains an unsafe entry"
                    )
                return ()
            if not workflow_entry.name.startswith("method_material_"):
                continue
            if not _WORKFLOW_PATTERN.fullmatch(workflow_entry.name):
                raise MethodMaterialError(
                    "Method-material workflow inventory contains an invalid identity"
                )
            if workflow_entry.is_symlink() or not workflow_entry.is_dir():
                raise MethodMaterialError(
                    "Method-material workflow inventory contains an unsafe entry"
                )
            final_root = workflow_entry / "final"
            if not final_root.exists():
                continue
            if final_root.is_symlink() or not final_root.is_dir():
                raise MethodMaterialError(
                    "Method-material terminal root is unsafe"
                )
            expected_resolution_id = _resolution_id(workflow_entry.name)
            result_entry = final_root / expected_resolution_id
            try:
                result_entry.lstat()
            except FileNotFoundError:
                continue
            except OSError as error:
                raise MethodMaterialError(
                    "Method-material terminal inventory could not be read"
                ) from error
            if (
                result_entry.name != expected_resolution_id
                or result_entry.is_symlink()
                or not result_entry.is_dir()
            ):
                raise MethodMaterialError(
                    "Method-material terminal identity is unsafe or unexpected"
                )
            try:
                manifest = self.load_manifest(
                    task_id=task_id,
                    workflow_id=workflow_entry.name,
                    resolution_id=expected_resolution_id,
                )
                manifest_path = result_entry / "method_material_manifest.json"
                manifest_reference = self.reference(
                    manifest_path,
                    artifact_type="method_material_manifest",
                )
            except EvidenceArtifactIntegrityError as error:
                raise MethodMaterialError(
                    "Method-material terminal Artifact integrity is invalid"
                ) from error
            try:
                events = RunEventStore(self._root).events(
                    task_id=task_id,
                    workflow_id=workflow_entry.name,
                )
            except RunEventError as error:
                raise MethodMaterialError(
                    "Method-material terminal event chain is invalid"
                ) from error
            expected_terminal = (
                RunStage.APPROVED
                if manifest["status"] == MaterialBatchStatus.COMPLETE.value
                else RunStage.BLOCKED
            )
            terminal_events = [
                event
                for event in events
                if event.stage in {RunStage.APPROVED, RunStage.BLOCKED}
                and event.outcome is RunEventOutcome.PASS
            ]
            if (
                len(terminal_events) != 1
                or terminal_events[0].stage is not expected_terminal
                or terminal_events[0].payload_sha256 != manifest_reference.sha256
            ):
                raise MethodMaterialError(
                    "Method-material terminal event does not bind its manifest"
                )
            source_identity = (
                str(manifest["source_full_text_workflow_id"]),
                str(manifest["source_full_text_materialization_id"]),
            )
            if source_identity not in verified_sources:
                self._verify_full_text_source_terminal(manifest)
                verified_sources.add(source_identity)
            inventory.append((manifest, manifest_reference))
        return tuple(inventory)

    def _verify_full_text_source_terminal(self, manifest: Mapping[str, Any]) -> None:
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["source_full_text_workflow_id"])
        materialization_id = str(manifest["source_full_text_materialization_id"])
        source_store = FullTextWorkflowStore(self._root)
        try:
            source = source_store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                materialization_id=materialization_id,
            )
            if (
                source["status"] != "COMPLETE"
                or not source["can_proceed_to_formal_appraisal"]
                or source["eligible_record_count"] != source["target_record_count"]
                or any(
                    not item["eligible_for_formal_appraisal"]
                    or item["method_id"] is None
                    or item["method_version"] is None
                    or item["section_snapshot_artifact"] is None
                    for item in source["records"]
                )
            ):
                raise MethodMaterialError(
                    "E2c0 source E2b terminal is not a complete appraisal batch"
                )
            source_path = (
                self._root
                / task_id
                / "workflows"
                / workflow_id
                / "final"
                / materialization_id
                / "full_text_method_manifest.json"
            )
            source_reference = source_store.reference(
                source_path,
                artifact_type="full_text_method_manifest",
                media_type="application/json",
            )
        except (EvidenceArtifactIntegrityError, FullTextError) as error:
            raise MethodMaterialError(
                "E2c0 source E2b terminal Artifact is invalid"
            ) from error
        try:
            events = RunEventStore(self._root).events(
                task_id=task_id,
                workflow_id=workflow_id,
            )
        except RunEventError as error:
            raise MethodMaterialError(
                "E2c0 source E2b event chain is invalid"
            ) from error
        terminal_events = [
            event
            for event in events
            if event.stage is RunStage.APPROVED
            and event.outcome is RunEventOutcome.PASS
        ]
        if (
            len(terminal_events) != 1
            or terminal_events[0].payload_sha256 != source_reference.sha256
        ):
            raise MethodMaterialError(
                "E2c0 source E2b terminal does not bind its manifest"
            )

    def _workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if (
            not _TASK_ID_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise MethodMaterialError("Invalid method-material workflow identity")
        path = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not path.is_relative_to(self._root):
            raise MethodMaterialError(
                "Method-material workflow path escapes run root"
            )
        return path


class OfficialMethodMaterialWorkflow:
    """Bind E2b methods to verified, unbundled official material."""

    def __init__(
        self,
        *,
        runs_root: Path,
        cache_root: Path,
        catalog: MethodMaterialCatalog | None = None,
        downloader: MethodMaterialDownloadClient | None = None,
        inspector: MethodMaterialInspector | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._store = MethodMaterialWorkflowStore(self._root)
        self._cache = MethodMaterialCache(cache_root)
        self._catalog = catalog or MethodMaterialCatalog()
        self._downloader = downloader or HTTPMethodMaterialDownloadClient()
        self._inspector = inspector or PDFMethodMaterialInspector()
        self._events = RunEventStore(self._root)
        self._clock = clock or (lambda: datetime.now(UTC))

    def materialize(
        self,
        *,
        task_id: str,
        full_text_workflow_id: str,
        full_text_materialization_id: str,
    ) -> dict[str, Any]:
        source, source_reference = self._load_source(
            task_id=task_id,
            workflow_id=full_text_workflow_id,
            materialization_id=full_text_materialization_id,
        )
        now = self._clock()
        if now.tzinfo is None:
            raise MethodMaterialError("E2c0 clock must be timezone-aware")
        now = now.astimezone(UTC)
        retrieval_date = now.date().isoformat()
        workflow_id = _workflow_id(
            task_id,
            full_text_workflow_id,
            full_text_materialization_id,
            source_reference.sha256,
            self._catalog.catalog_version,
            self._catalog.snapshot_sha256,
            retrieval_date,
        )
        resolution_id = _resolution_id(workflow_id)
        if self._store.final_exists(
            task_id=task_id,
            workflow_id=workflow_id,
            resolution_id=resolution_id,
        ):
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                resolution_id=resolution_id,
            )
            state = self._append_terminal_if_needed(manifest)
            return {
                "status": manifest["status"],
                "run_state": state,
                "method_material_manifest": manifest,
            }

        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.FULL_TEXT_METHOD_APPROVED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:source",
            payload_sha256=source_reference.sha256,
        )
        if state.current_stage is RunStage.FULL_TEXT_METHOD_APPROVED:
            snapshot = self._catalog.snapshot_payload(
                snapshotted_at_utc=now.isoformat()
            )
            snapshot_reference = self._store.write_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="method_material_catalog_snapshot",
                payload=snapshot,
            )
            self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.METHOD_MATERIAL_CATALOG_SNAPSHOTTED,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:catalog",
                payload_sha256=snapshot_reference.sha256,
            )
        else:
            snapshot = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="method_material_catalog_snapshot",
            )
            _validate_catalog_snapshot(snapshot)
            snapshot_reference = self._store.reference(
                self._store.resolve(
                    (
                        Path(task_id)
                        / "workflows"
                        / workflow_id
                        / "method_material_catalog_snapshot.json"
                    ).as_posix()
                ),
                artifact_type="method_material_catalog_snapshot",
            )

        if (
            state.current_stage
            is RunStage.METHOD_MATERIAL_RESOLUTION_COMPLETED
        ):
            resolution = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="method_material_resolution",
            )
            _validate_resolution_semantics(resolution)
            resolution_reference = self._store.reference(
                self._store.resolve(
                    (
                        Path(task_id)
                        / "workflows"
                        / workflow_id
                        / "method_material_resolution.json"
                    ).as_posix()
                ),
                artifact_type="method_material_resolution",
            )
        else:
            try:
                resolution = self._resolve_materials(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    source=source,
                    snapshot_reference=snapshot_reference,
                    retrieval_date=retrieval_date,
                    resolved_at_utc=str(snapshot["snapshotted_at_utc"]),
                )
            except Exception as error:
                self._append_failure(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    error=error,
                )
                raise
            resolution_reference = self._store.write_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="method_material_resolution",
                payload=resolution,
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.METHOD_MATERIAL_RESOLUTION_COMPLETED,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:resolution",
                payload_sha256=resolution_reference.sha256,
            )
        manifest = self._build_manifest(
            source=source,
            source_reference=source_reference,
            workflow_id=workflow_id,
            resolution_id=resolution_id,
            resolution=resolution,
            snapshot_reference=snapshot_reference,
            resolution_reference=resolution_reference,
            event_log_relative_path=state.event_log_relative_path,
        )
        manifest_reference = self._store.persist_manifest(manifest)
        terminal = (
            RunStage.APPROVED
            if manifest["status"] == MaterialBatchStatus.COMPLETE.value
            else RunStage.BLOCKED
        )
        _, terminal_state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=terminal,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=manifest_reference.sha256,
        )
        return {
            "status": manifest["status"],
            "run_state": terminal_state.to_dict(),
            "method_material_manifest": manifest,
        }

    def _load_source(
        self,
        *,
        task_id: str,
        workflow_id: str,
        materialization_id: str,
    ) -> tuple[dict[str, Any], EvidenceArtifactReference]:
        if (
            not _TASK_ID_PATTERN.fullmatch(task_id)
            or not _FULL_TEXT_WORKFLOW_PATTERN.fullmatch(workflow_id)
            or not _FULL_TEXT_RESULT_PATTERN.fullmatch(materialization_id)
        ):
            raise MethodMaterialError("Invalid E2c0 source identity")
        source_store = FullTextWorkflowStore(self._root)
        source = source_store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            materialization_id=materialization_id,
        )
        if (
            source["status"] != "COMPLETE"
            or not source["can_proceed_to_formal_appraisal"]
            or source["eligible_record_count"] != source["target_record_count"]
            or any(
                not item["eligible_for_formal_appraisal"]
                or item["method_id"] is None
                or item["method_version"] is None
                or item["section_snapshot_artifact"] is None
                for item in source["records"]
            )
        ):
            raise MethodMaterialError(
                "Only a complete E2b batch may enter method-material resolution"
            )
        source_path = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / materialization_id
            / "full_text_method_manifest.json"
        )
        source_reference = source_store.reference(
            source_path,
            artifact_type="full_text_method_manifest",
            media_type="application/json",
        )
        terminal = [
            event
            for event in self._events.events(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            if event.stage is RunStage.APPROVED
            and event.outcome is RunEventOutcome.PASS
        ]
        if (
            len(terminal) != 1
            or terminal[0].payload_sha256 != source_reference.sha256
        ):
            raise EvidenceArtifactIntegrityError(
                "E2b terminal event does not bind its manifest"
            )
        return source, source_reference

    def _resolve_materials(
        self,
        *,
        task_id: str,
        workflow_id: str,
        source: Mapping[str, Any],
        snapshot_reference: EvidenceArtifactReference,
        retrieval_date: str,
        resolved_at_utc: str,
    ) -> dict[str, Any]:
        method_keys = sorted(
            {
                (str(item["method_id"]), str(item["method_version"]))
                for item in source["records"]
            }
        )
        records: list[dict[str, Any]] = []
        for method_id, method_version in method_keys:
            binding = self._catalog.binding(method_id, method_version)
            if binding.status is MaterialBindingStatus.PENDING_VERIFICATION:
                records.append(
                    _unavailable_record(binding)
                )
                continue
            if (
                binding.max_bytes is None
                or binding.max_pages is None
                or binding.media_type != "application/pdf"
            ):
                raise MethodMaterialError(
                    "Verified material binding lacks enforced limits"
                )
            downloaded = self._downloader.download(binding)
            if downloaded.final_host not in binding.allowed_hosts:
                raise MethodMaterialError(
                    "Method material final host is outside allowlist"
                )
            if (
                downloaded.response_media_type
                not in _ALLOWED_PDF_RESPONSE_TYPES
            ):
                raise MethodMaterialError(
                    "Method material response is not an allowed PDF type"
                )
            if (
                not downloaded.content
                or len(downloaded.content) > binding.max_bytes
            ):
                raise MethodMaterialError(
                    "Method material bytes violate catalog limit"
                )
            inspection = self._inspector.inspect(
                downloaded.content,
                max_pages=binding.max_pages,
                required_markers=binding.required_markers,
            )
            file_sha256 = _sha256(downloaded.content)
            cache_key = self._cache.persist(
                method_id=method_id,
                method_version=method_version,
                content=downloaded.content,
            )
            records.append(
                {
                    "method_id": method_id,
                    "method_version": method_version,
                    "material_status": (
                        MaterialResolutionStatus.VERIFIED_EXTERNAL_MATERIAL.value
                    ),
                    "source_page_url": binding.source_page_url,
                    "download_url": binding.download_url,
                    "license": binding.license,
                    "redistribution_policy": binding.redistribution_policy,
                    "trust_boundary": (
                        "UNTRUSTED_EXTERNAL_METHOD_MATERIAL"
                    ),
                    "file_sha256": file_sha256,
                    "byte_size": len(downloaded.content),
                    "media_type": binding.media_type,
                    "final_host": downloaded.final_host,
                    "page_count": inspection.page_count,
                    "extracted_character_count": (
                        inspection.extracted_character_count
                    ),
                    "normalized_text_sha256": (
                        inspection.normalized_text_sha256
                    ),
                    "required_markers_verified": (
                        inspection.required_markers_verified
                    ),
                    "encrypted": inspection.encrypted,
                    "javascript_present": inspection.javascript_present,
                    "cache_key": cache_key,
                    "request_attempts": downloaded.request_attempts,
                    "reason": (
                        "Official material was fetched, inspected, hash-bound, "
                        "and cached outside run Artifacts."
                    ),
                }
            )
        verified_count = sum(
            item["material_status"]
            == MaterialResolutionStatus.VERIFIED_EXTERNAL_MATERIAL.value
            for item in records
        )
        resolution = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "task_id": task_id,
            "source_full_text_workflow_id": source["workflow_id"],
            "source_full_text_materialization_id": source[
                "materialization_id"
            ],
            "catalog_version": self._catalog.catalog_version,
            "catalog_sha256": self._catalog.snapshot_sha256,
            "retrieval_date_utc": retrieval_date,
            "resolved_at_utc": resolved_at_utc,
            "records": records,
            "verified_material_count": verified_count,
            "unavailable_material_count": len(records) - verified_count,
            "method_material_catalog_snapshot": _reference_to_dict(
                snapshot_reference
            ),
        }
        _validate_resolution_semantics(resolution)
        return resolution

    def _build_manifest(
        self,
        *,
        source: Mapping[str, Any],
        source_reference: EvidenceArtifactReference,
        workflow_id: str,
        resolution_id: str,
        resolution: Mapping[str, Any],
        snapshot_reference: EvidenceArtifactReference,
        resolution_reference: EvidenceArtifactReference,
        event_log_relative_path: str,
    ) -> dict[str, Any]:
        status = (
            MaterialBatchStatus.COMPLETE
            if resolution["unavailable_material_count"] == 0
            else MaterialBatchStatus.BLOCKED
        )
        warnings = [
            (
                f"{item['method_id']}@{item['method_version']} has no verified "
                "runtime material binding."
            )
            for item in resolution["records"]
            if item["material_status"]
            == MaterialResolutionStatus.MATERIAL_BINDING_UNAVAILABLE.value
        ]
        warnings.append(
            "Official method files remain outside run Artifacts and cannot be "
            "redistributed with this result."
        )
        manifest = {
            "schema_version": "1.0.0",
            "capability_id": (
                "pca.evidence.official_method_material_resolution"
            ),
            "capability_version": "0.1.0",
            "resolution_id": resolution_id,
            "workflow_id": workflow_id,
            "task_id": source["task_id"],
            "source_full_text_workflow_id": source["workflow_id"],
            "source_full_text_materialization_id": source[
                "materialization_id"
            ],
            "claim_id": source["claim_id"],
            "target_claim": source["target_claim"],
            "retrieval_date_utc": resolution["retrieval_date_utc"],
            "resolved_at_utc": resolution["resolved_at_utc"],
            "status": status.value,
            "unique_method_count": len(resolution["records"]),
            "verified_material_count": resolution[
                "verified_material_count"
            ],
            "unavailable_material_count": resolution[
                "unavailable_material_count"
            ],
            "catalog_version": resolution["catalog_version"],
            "catalog_sha256": resolution["catalog_sha256"],
            "records": resolution["records"],
            "source_artifacts": [_reference_to_dict(source_reference)],
            "stage_artifacts": [
                _reference_to_dict(snapshot_reference),
                _reference_to_dict(resolution_reference),
            ],
            "artifact_index_relative_path": (
                Path(source["task_id"])
                / "workflows"
                / workflow_id
                / "final"
                / resolution_id
                / "artifact_index.json"
            ).as_posix(),
            "run_event_log_relative_path": event_log_relative_path,
            "risk_of_bias_assessed": False,
            "applicability_assessed": False,
            "grade_certainty_assessed": False,
            "body_of_evidence_synthesized": False,
            "human_adjudication_completed": False,
            "can_proceed_to_appraisal_dossier": (
                status is MaterialBatchStatus.COMPLETE
            ),
            "can_enter_claim_ledger": False,
            "warnings": warnings,
        }
        _validate_manifest_semantics(manifest)
        return manifest

    def _append_failure(
        self,
        *,
        task_id: str,
        workflow_id: str,
        error: Exception,
    ) -> None:
        digest = _sha256(f"{type(error).__name__}:{error}".encode())
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.METHOD_MATERIAL_RESOLUTION_COMPLETED,
            outcome=RunEventOutcome.FAIL,
            idempotency_key=f"{workflow_id}:resolution-fail:{digest[:12]}",
            payload_sha256=digest,
            error_code="METHOD_MATERIAL_RESOLUTION_FAILED",
        )

    def _append_terminal_if_needed(
        self,
        manifest: Mapping[str, Any],
    ) -> dict[str, Any]:
        terminal = (
            RunStage.APPROVED
            if manifest["status"] == MaterialBatchStatus.COMPLETE.value
            else RunStage.BLOCKED
        )
        manifest_path = (
            self._root
            / str(manifest["task_id"])
            / "workflows"
            / str(manifest["workflow_id"])
            / "final"
            / str(manifest["resolution_id"])
            / "method_material_manifest.json"
        )
        reference = self._store.reference(
            manifest_path,
            artifact_type="method_material_manifest",
        )
        _, state = self._events.append(
            task_id=str(manifest["task_id"]),
            workflow_id=str(manifest["workflow_id"]),
            stage=terminal,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{manifest['workflow_id']}:terminal",
            payload_sha256=reference.sha256,
        )
        return state.to_dict()


def locate_default_method_material_catalog() -> Path:
    candidates = [
        Path.cwd() / "registry" / "method_materials" / "catalog.json"
    ]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "registry" / "method_materials" / "catalog.json"
        for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "registry" / "method_materials" / "catalog.json"
    if candidate.is_file():
        return candidate
    raise MethodMaterialError(
        "Could not locate registry/method_materials/catalog.json"
    )


def _parse_catalog(
    payload: Mapping[str, Any],
) -> tuple[str, dict[tuple[str, str], MethodMaterialBinding]]:
    if set(payload) != {"schema_version", "catalog_version", "bindings"}:
        raise MethodMaterialError("Method Material Catalog fields differ")
    version = payload["catalog_version"]
    if (
        payload["schema_version"] != "1.0.0"
        or not isinstance(version, str)
        or not _VERSION_PATTERN.fullmatch(version)
        or not isinstance(payload["bindings"], list)
        or not payload["bindings"]
    ):
        raise MethodMaterialError("Method Material Catalog header is invalid")
    result: dict[tuple[str, str], MethodMaterialBinding] = {}
    expected = {
        "method_id",
        "method_version",
        "status",
        "source_page_url",
        "download_url",
        "allowed_hosts",
        "media_type",
        "max_bytes",
        "max_pages",
        "extraction_strategy",
        "required_markers",
        "license",
        "redistribution_policy",
        "verified_on",
        "rationale",
    }
    for raw in payload["bindings"]:
        if not isinstance(raw, dict) or set(raw) != expected:
            raise MethodMaterialError(
                "Method Material binding fields differ"
            )
        try:
            status = MaterialBindingStatus(str(raw["status"]))
        except ValueError as error:
            raise MethodMaterialError(
                "Method Material binding status is invalid"
            ) from error
        method_id = _required_string(raw, "method_id")
        method_version = _required_string(raw, "method_version")
        if (
            not _METHOD_ID_PATTERN.fullmatch(method_id)
            or not _VERSION_PATTERN.fullmatch(method_version)
        ):
            raise MethodMaterialError(
                "Method Material binding identity is invalid"
            )
        source_page_url = _required_https(raw, "source_page_url")
        download_url = _optional_https(raw["download_url"], "download_url")
        allowed_hosts = _string_tuple(raw["allowed_hosts"], "allowed_hosts")
        if any(not _HOST_PATTERN.fullmatch(item) for item in allowed_hosts):
            raise MethodMaterialError(
                "Method Material allowed host is invalid"
            )
        required_markers = _string_tuple(
            raw["required_markers"],
            "required_markers",
        )
        media_type = raw["media_type"]
        max_bytes = _optional_positive_int(raw["max_bytes"], "max_bytes")
        max_pages = _optional_positive_int(raw["max_pages"], "max_pages")
        extraction_strategy = raw["extraction_strategy"]
        verified_on = raw["verified_on"]
        if status is MaterialBindingStatus.RUNTIME_FETCH_VERIFIED:
            if (
                download_url is None
                or not allowed_hosts
                or media_type != "application/pdf"
                or max_bytes is None
                or max_bytes > 20_000_000
                or max_pages is None
                or max_pages > 500
                or extraction_strategy != "PYPDF_TEXT_V1"
                or len(required_markers) < 3
                or not isinstance(verified_on, str)
            ):
                raise MethodMaterialError(
                    "Verified Method Material binding is incomplete"
                )
            try:
                date.fromisoformat(verified_on)
            except ValueError as error:
                raise MethodMaterialError(
                    "Method Material verified date is invalid"
                ) from error
            _validate_download_url(download_url, allowed_hosts)
        elif any(
            item is not None
            for item in (
                download_url,
                media_type,
                max_bytes,
                max_pages,
                extraction_strategy,
                verified_on,
            )
        ) or allowed_hosts or required_markers:
            raise MethodMaterialError(
                "Pending Method Material binding cannot expose fetch fields"
            )
        binding = MethodMaterialBinding(
            method_id=method_id,
            method_version=method_version,
            status=status,
            source_page_url=source_page_url,
            download_url=download_url,
            allowed_hosts=allowed_hosts,
            media_type=media_type,
            max_bytes=max_bytes,
            max_pages=max_pages,
            extraction_strategy=extraction_strategy,
            required_markers=required_markers,
            license=_required_string(raw, "license"),
            redistribution_policy=_required_string(
                raw,
                "redistribution_policy",
            ),
            verified_on=verified_on,
            rationale=_required_string(raw, "rationale"),
        )
        key = (method_id, method_version)
        if key in result:
            raise MethodMaterialError(
                f"Duplicate Method Material binding: {method_id}@{method_version}"
            )
        result[key] = binding
    return version, result


def _unavailable_record(
    binding: MethodMaterialBinding,
) -> dict[str, Any]:
    return {
        "method_id": binding.method_id,
        "method_version": binding.method_version,
        "material_status": (
            MaterialResolutionStatus.MATERIAL_BINDING_UNAVAILABLE.value
        ),
        "source_page_url": binding.source_page_url,
        "download_url": None,
        "license": binding.license,
        "redistribution_policy": binding.redistribution_policy,
        "trust_boundary": "UNTRUSTED_EXTERNAL_METHOD_MATERIAL",
        "file_sha256": None,
        "byte_size": None,
        "media_type": None,
        "final_host": None,
        "page_count": None,
        "extracted_character_count": None,
        "normalized_text_sha256": None,
        "required_markers_verified": False,
        "encrypted": False,
        "javascript_present": False,
        "cache_key": None,
        "request_attempts": None,
        "reason": binding.rationale,
    }


def _validate_catalog_snapshot(payload: Mapping[str, Any]) -> None:
    _validate_schema(payload, "method_material_catalog_snapshot.schema.json")
    source = payload["source_file"]
    _validate_schema(
        source["payload"],
        "method_material_catalog.schema.json",
    )
    if source["canonical_payload_sha256"] != _sha256(
        _canonical_json_bytes(source["payload"])
    ):
        raise EvidenceArtifactIntegrityError(
            "Method Material Catalog canonical hash differs"
        )
    aggregate = hashlib.sha256()
    aggregate.update(source["name"].encode())
    aggregate.update(b"\0")
    aggregate.update(source["sha256"].encode())
    aggregate.update(b"\0")
    if aggregate.hexdigest() != payload["snapshot_sha256"]:
        raise EvidenceArtifactIntegrityError(
            "Method Material Catalog snapshot hash differs"
        )
    if (
        payload["catalog_version"]
        != source["payload"]["catalog_version"]
    ):
        raise EvidenceArtifactIntegrityError(
            "Method Material Catalog version differs inside snapshot"
        )
    try:
        snapshotted_at = datetime.fromisoformat(
            str(payload["snapshotted_at_utc"])
        )
    except ValueError as error:
        raise MethodMaterialError(
            "Method Material snapshot time is invalid"
        ) from error
    if snapshotted_at.tzinfo is None:
        raise MethodMaterialError(
            "Method Material snapshot time must be timezone-aware"
        )


def _validate_resolution_semantics(payload: Mapping[str, Any]) -> None:
    records = payload["records"]
    identities = tuple(
        (item["method_id"], item["method_version"]) for item in records
    )
    if (
        not records
        or identities != tuple(sorted(identities))
        or len(identities) != len(set(identities))
    ):
        raise MethodMaterialError(
            "Method-material resolution records are not unique and sorted"
        )
    verified = sum(
        item["material_status"]
        == MaterialResolutionStatus.VERIFIED_EXTERNAL_MATERIAL.value
        for item in records
    )
    if (
        payload["verified_material_count"] != verified
        or payload["unavailable_material_count"] != len(records) - verified
    ):
        raise MethodMaterialError(
            "Method-material resolution counts differ from records"
        )
    catalog_reference = _reference_from_dict(
        payload["method_material_catalog_snapshot"]
    )
    if (
        catalog_reference.artifact_type
        != "method_material_catalog_snapshot"
    ):
        raise MethodMaterialError(
            "Method-material resolution lacks Catalog snapshot"
        )
    for item in records:
        if (
            item["trust_boundary"]
            != "UNTRUSTED_EXTERNAL_METHOD_MATERIAL"
        ):
            raise MethodMaterialError(
                "Method material trust boundary is invalid"
            )
        if (
            item["material_status"]
            == MaterialResolutionStatus.VERIFIED_EXTERNAL_MATERIAL.value
        ):
            cache_key = item["cache_key"]
            expected_suffix = f"{item['file_sha256']}.pdf"
            if (
                not isinstance(cache_key, str)
                or Path(cache_key).is_absolute()
                or ".." in Path(cache_key).parts
                or Path(cache_key).parts[:2]
                != (item["method_id"], item["method_version"])
                or not cache_key.endswith(expected_suffix)
                or item["encrypted"]
                or item["javascript_present"]
                or not item["required_markers_verified"]
            ):
                raise MethodMaterialError(
                    "Verified method-material record is inconsistent"
                )
        elif any(
            item[field] is not None
            for field in (
                "download_url",
                "file_sha256",
                "byte_size",
                "media_type",
                "final_host",
                "page_count",
                "extracted_character_count",
                "normalized_text_sha256",
                "cache_key",
                "request_attempts",
            )
        ) or item["required_markers_verified"]:
            raise MethodMaterialError(
                "Unavailable method-material record exposes material data"
            )


def _validate_manifest_semantics(payload: Mapping[str, Any]) -> None:
    _validate_schema(payload, "method_material_manifest.schema.json")
    records = payload["records"]
    verified = sum(
        item["material_status"]
        == MaterialResolutionStatus.VERIFIED_EXTERNAL_MATERIAL.value
        for item in records
    )
    unavailable = len(records) - verified
    expected_status = (
        MaterialBatchStatus.COMPLETE.value
        if unavailable == 0
        else MaterialBatchStatus.BLOCKED.value
    )
    if (
        payload["unique_method_count"] != len(records)
        or payload["verified_material_count"] != verified
        or payload["unavailable_material_count"] != unavailable
        or payload["status"] != expected_status
        or payload["can_proceed_to_appraisal_dossier"]
        != (expected_status == MaterialBatchStatus.COMPLETE.value)
        or payload["risk_of_bias_assessed"]
        or payload["applicability_assessed"]
        or payload["grade_certainty_assessed"]
        or payload["body_of_evidence_synthesized"]
        or payload["human_adjudication_completed"]
        or payload["can_enter_claim_ledger"]
    ):
        raise MethodMaterialError(
            "Method-material terminal gates are inconsistent"
        )
    _validate_resolution_semantics(
        {
            "records": records,
            "verified_material_count": verified,
            "unavailable_material_count": unavailable,
            "method_material_catalog_snapshot": payload[
                "stage_artifacts"
            ][0],
        }
    )
    source_reference = _reference_from_dict(payload["source_artifacts"][0])
    if source_reference.artifact_type != "full_text_method_manifest":
        raise MethodMaterialError(
            "Method-material source Artifact type is invalid"
        )
    stage_types = tuple(
        _reference_from_dict(item).artifact_type
        for item in payload["stage_artifacts"]
    )
    if stage_types != (
        "method_material_catalog_snapshot",
        "method_material_resolution",
    ):
        raise MethodMaterialError(
            "Method-material stage Artifact types are invalid"
        )
    expected_workflow = _workflow_id(
        str(payload["task_id"]),
        str(payload["source_full_text_workflow_id"]),
        str(payload["source_full_text_materialization_id"]),
        source_reference.sha256,
        str(payload["catalog_version"]),
        str(payload["catalog_sha256"]),
        str(payload["retrieval_date_utc"]),
    )
    if (
        payload["workflow_id"] != expected_workflow
        or payload["resolution_id"] != _resolution_id(expected_workflow)
    ):
        raise MethodMaterialError(
            "Method-material terminal identity is inconsistent"
        )


def _workflow_id(
    task_id: str,
    source_workflow_id: str,
    source_materialization_id: str,
    source_sha256: str,
    catalog_version: str,
    catalog_sha256: str,
    retrieval_date: str,
) -> str:
    identity = (
        f"{task_id}|{source_workflow_id}|{source_materialization_id}|"
        f"{source_sha256}|{catalog_version}|{catalog_sha256}|{retrieval_date}"
    )
    return (
        "method_material_"
        + hashlib.sha256(identity.encode()).hexdigest()[:16]
    )


def _resolution_id(workflow_id: str) -> str:
    return (
        "method_material_result_"
        + hashlib.sha256(workflow_id.encode()).hexdigest()[:16]
    )


def _validate_download_url(
    url: str,
    allowed_hosts: tuple[str, ...],
) -> None:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme != "https"
        or not host
        or host not in allowed_hosts
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise MethodMaterialError(
            "Method material URL or redirect is outside allowlist"
        )


def _retry_delay(headers: httpx.Headers, attempt: int) -> float:
    value = headers.get("retry-after", "")
    try:
        delay = float(value)
    except ValueError:
        delay = float(attempt)
    return max(0.0, min(delay, 30.0))


def _reference_to_dict(
    reference: EvidenceArtifactReference,
) -> dict[str, Any]:
    return {
        "artifact_type": reference.artifact_type,
        "relative_path": reference.relative_path,
        "sha256": reference.sha256,
        "byte_size": reference.byte_size,
        "media_type": reference.media_type,
    }


def _reference_from_dict(payload: Any) -> EvidenceArtifactReference:
    expected = {
        "artifact_type",
        "relative_path",
        "sha256",
        "byte_size",
        "media_type",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise EvidenceArtifactIntegrityError(
            "Invalid method-material Artifact reference"
        )
    byte_size = payload["byte_size"]
    if (
        not isinstance(byte_size, int)
        or isinstance(byte_size, bool)
        or byte_size < 1
    ):
        raise EvidenceArtifactIntegrityError(
            "Invalid method-material Artifact byte size"
        )
    reference = EvidenceArtifactReference(
        artifact_type=str(payload["artifact_type"]),
        relative_path=str(payload["relative_path"]),
        sha256=str(payload["sha256"]),
        byte_size=byte_size,
        media_type=str(payload["media_type"]),
    )
    if (
        not reference.artifact_type
        or not reference.relative_path
        or Path(reference.relative_path).is_absolute()
        or ".." in Path(reference.relative_path).parts
        or not _SHA256_PATTERN.fullmatch(reference.sha256)
        or reference.media_type != "application/json"
    ):
        raise EvidenceArtifactIntegrityError(
            "Invalid method-material Artifact reference values"
        )
    return reference


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    schema = _read_json_object(_locate_schema(schema_name))
    try:
        check_schema(schema)
        jsonschema.validate(payload, schema, format_checker=jsonschema.FormatChecker())
    except (jsonschema.SchemaError, jsonschema.ValidationError) as error:
        raise MethodMaterialError(
            f"{schema_name} validation failed: {error.message}"
        ) from error


def _locate_schema(schema_name: str) -> Path:
    candidates = [Path.cwd() / "schemas" / schema_name]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "schemas" / schema_name for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "schemas" / schema_name
    if candidate.is_file():
        return candidate
    raise MethodMaterialError(f"Cannot locate schema: {schema_name}")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MethodMaterialError(f"Cannot read JSON object: {path}") from error
    if not isinstance(payload, dict):
        raise MethodMaterialError(f"JSON file must contain an object: {path}")
    return payload


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\n"
    )


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def _required_string(payload: Mapping[str, Any], field: str) -> str:
    value = payload[field]
    if not isinstance(value, str) or not value.strip():
        raise MethodMaterialError(f"{field} must be a non-empty string")
    return value.strip()


def _required_https(payload: Mapping[str, Any], field: str) -> str:
    value = _required_string(payload, field)
    if not value.startswith("https://"):
        raise MethodMaterialError(f"{field} must use HTTPS")
    return value


def _optional_https(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.startswith("https://"):
        raise MethodMaterialError(f"{field} must be null or HTTPS")
    return value


def _optional_positive_int(value: Any, field: str) -> int | None:
    if value is None:
        return None
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
    ):
        raise MethodMaterialError(
            f"{field} must be null or a positive integer"
        )
    return value


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise MethodMaterialError(f"{field} must be a string list")
    result = tuple(item.strip() for item in value)
    if len(result) != len(set(result)):
        raise MethodMaterialError(f"{field} contains duplicates")
    return result


def _reject_configured_credentials(content: bytes) -> None:
    configured: list[str] = []
    for key, value in os.environ.items():
        lowered = key.lower()
        if not value:
            continue
        if lowered in SENSITIVE_FIELD_NAMES or lowered.endswith(
            ("_api_key", "_token", "_secret")
        ):
            configured.append(value)
    for value in configured:
        if value.encode() in content:
            raise MethodMaterialError(
                "Configured credential value cannot be persisted"
            )


def _write_private(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_private(path, content)


def _write_immutable(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != content:
            raise MethodMaterialError(
                f"Existing immutable file differs: {path.name}"
            )
        return
    _write_private(path, content)
