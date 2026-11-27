"""Immutable private Store for managed Relevance screening entries."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.relevance_entry import (
    RelevanceEntryError,
    RelevanceScreeningEntry,
    validate_relevance_entry,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    SENSITIVE_FIELD_NAMES_V1,
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ENTRY_ID_PATTERN = re.compile(r"^relevance_entry_[0-9a-f]{16}$")
_ENTRY_FILE = "relevance_screening_entry.json"
_INDEX_FILE = "artifact_index.json"
_LOCK_FILE = ".relevance_entries.lock"


class RelevanceScreeningEntryStoreError(RuntimeError):
    """Raised when a managed Relevance entry Store cannot be trusted."""


@dataclass(frozen=True, slots=True)
class RelevanceScreeningEntryBundle:
    entry: RelevanceScreeningEntry
    entry_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class RelevanceScreeningEntryStore:
    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def persist(self, entry: RelevanceScreeningEntry) -> RelevanceScreeningEntryBundle:
        self._validate_entry(entry)
        self._verify_source_artifacts(entry)
        collection = self._collection(entry.task_id)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=RelevanceScreeningEntryStoreError,
            invalid_directory_message="Relevance entry Store directory is unsafe",
            create=True,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=RelevanceScreeningEntryStoreError,
            invalid_lock_message="Relevance entry Store lock is unsafe",
        ):
            target = collection / entry.relevance_entry_id
            if target.exists():
                existing = self._load_unlocked(
                    task_id=entry.task_id,
                    relevance_entry_id=entry.relevance_entry_id,
                )
                if existing.entry != entry:
                    raise RelevanceScreeningEntryStoreError(
                        "Relevance entry ID collided with different content"
                    )
                return existing
            entry_content = _canonical(entry.to_dict())
            _reject_credentials(entry_content)
            _validate_schema(
                entry.to_dict(),
                self._schemas / "relevance_screening_entry.schema.json",
            )
            index = self._build_index(entry, entry_content)
            index_content = _canonical(index)
            _reject_credentials(index_content)
            _validate_schema(
                index,
                self._schemas / "relevance_screening_entry_artifact_index.schema.json",
            )
            staging = Path(
                tempfile.mkdtemp(prefix=".pending-relevance-entry-", dir=collection)
            )
            staging.chmod(0o700)
            try:
                write_private(staging / _ENTRY_FILE, entry_content)
                write_private(staging / _INDEX_FILE, index_content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(collection)
            except BaseException:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
            return self._load_unlocked(
                task_id=entry.task_id,
                relevance_entry_id=entry.relevance_entry_id,
            )

    def load(
        self,
        *,
        task_id: str,
        relevance_entry_id: str,
    ) -> RelevanceScreeningEntryBundle:
        _validate_task_id(task_id)
        _validate_entry_id(relevance_entry_id)
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=RelevanceScreeningEntryStoreError,
            invalid_directory_message="Relevance entry Store directory is unsafe",
            create=False,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=RelevanceScreeningEntryStoreError,
            invalid_lock_message="Relevance entry Store lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(
                task_id=task_id,
                relevance_entry_id=relevance_entry_id,
            )

    def _load_unlocked(
        self,
        *,
        task_id: str,
        relevance_entry_id: str,
    ) -> RelevanceScreeningEntryBundle:
        target = self._collection(task_id) / relevance_entry_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=RelevanceScreeningEntryStoreError,
            invalid_directory_message="Relevance entry bundle directory is unsafe",
            create=False,
        )
        if {path.name for path in target.iterdir()} != {_ENTRY_FILE, _INDEX_FILE}:
            raise RelevanceScreeningEntryStoreError(
                "Relevance entry bundle file set changed"
            )
        entry_payload, entry_content = _read_canonical_json(target / _ENTRY_FILE)
        index, index_content = _read_canonical_json(target / _INDEX_FILE)
        _validate_schema(
            entry_payload,
            self._schemas / "relevance_screening_entry.schema.json",
        )
        _validate_schema(
            index,
            self._schemas / "relevance_screening_entry_artifact_index.schema.json",
        )
        try:
            entry = RelevanceScreeningEntry.from_dict(entry_payload)
        except RelevanceEntryError as error:
            raise RelevanceScreeningEntryStoreError(
                "Persisted Relevance entry is invalid"
            ) from error
        if entry.task_id != task_id or entry.relevance_entry_id != relevance_entry_id:
            raise RelevanceScreeningEntryStoreError(
                "Relevance entry path identity drifted"
            )
        self._verify_source_artifacts(entry)
        expected_index = self._build_index(entry, entry_content)
        if index != expected_index:
            raise RelevanceScreeningEntryStoreError(
                "Relevance entry Artifact index drifted"
            )
        entry_artifact = artifact_reference(
            artifact_type="relevance_screening_entry",
            relative_path=(
                Path(task_id)
                / "relevance_entries"
                / relevance_entry_id
                / _ENTRY_FILE
            ).as_posix(),
            content=entry_content,
        )
        index_artifact = artifact_reference(
            artifact_type="relevance_screening_entry_artifact_index",
            relative_path=(
                Path(task_id)
                / "relevance_entries"
                / relevance_entry_id
                / _INDEX_FILE
            ).as_posix(),
            content=index_content,
        )
        return RelevanceScreeningEntryBundle(
            entry=entry,
            entry_artifact=entry_artifact,
            artifact_index=index,
            artifact_index_artifact=index_artifact,
        )

    def _validate_entry(self, entry: RelevanceScreeningEntry) -> None:
        try:
            validate_relevance_entry(entry)
        except RelevanceEntryError as error:
            raise RelevanceScreeningEntryStoreError(
                "Relevance entry failed identity validation"
            ) from error
        _validate_task_id(entry.task_id)
        _validate_entry_id(entry.relevance_entry_id)

    def _verify_source_artifacts(self, entry: RelevanceScreeningEntry) -> None:
        for reference in entry.source_artifacts.values():
            relative = Path(str(reference["relative_path"]))
            if relative.is_absolute() or any(part == ".." for part in relative.parts):
                raise RelevanceScreeningEntryStoreError(
                    "Relevance source Artifact path is unsafe"
                )
            path = (self._root / relative).resolve()
            if not path.is_relative_to(self._root):
                raise RelevanceScreeningEntryStoreError(
                    "Relevance source Artifact escapes the runs root"
                )
            content = _read_private_bytes(path)
            if (
                len(content) != reference["byte_size"]
                or hashlib.sha256(content).hexdigest() != reference["sha256"]
            ):
                raise RelevanceScreeningEntryStoreError(
                    "Relevance source Artifact hash or size drifted"
                )

    def _build_index(
        self,
        entry: RelevanceScreeningEntry,
        entry_content: bytes,
    ) -> dict[str, Any]:
        reference = artifact_reference(
            artifact_type="relevance_screening_entry",
            relative_path=(
                Path(entry.task_id)
                / "relevance_entries"
                / entry.relevance_entry_id
                / _ENTRY_FILE
            ).as_posix(),
            content=entry_content,
        )
        identity = {
            "task_id": entry.task_id,
            "relevance_entry_id": entry.relevance_entry_id,
            "files": [reference],
        }
        return {
            "schema_version": "0.1.0",
            "artifact_index_id": (
                "relevance_entry_index_"
                f"{hashlib.sha256(_canonical(identity)).hexdigest()[:16]}"
            ),
            "task_id": entry.task_id,
            "relevance_entry_id": entry.relevance_entry_id,
            "terminal_status": "RELEVANCE_MODEL_ACCESS_DECISION_REQUIRED",
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": list(SENSITIVE_FIELD_NAMES_V1),
            },
            "files": [reference],
        }

    def _collection(self, task_id: str) -> Path:
        return self._root / task_id / "relevance_entries"


def _canonical(payload: dict[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=RelevanceScreeningEntryStoreError,
        error_message="Relevance entry JSON cannot be canonicalized",
    )


def _read_canonical_json(path: Path) -> tuple[dict[str, Any], bytes]:
    content = _read_private_bytes(path)
    _reject_credentials(content)
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise RelevanceScreeningEntryStoreError(
            "Relevance entry Artifact is not JSON"
        ) from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise RelevanceScreeningEntryStoreError(
            "Relevance entry Artifact is not canonical JSON"
        )
    return payload, content


def _read_private_bytes(path: Path) -> bytes:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise RelevanceScreeningEntryStoreError(
            "Relevance entry Artifact cannot be inspected"
        ) from error
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise RelevanceScreeningEntryStoreError(
            "Relevance entry Artifact is unsafe"
        )
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        current = os.fstat(descriptor)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or current.st_ino != metadata.st_ino
            or current.st_dev != metadata.st_dev
        ):
            raise RelevanceScreeningEntryStoreError(
                "Relevance entry Artifact changed during read"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            return handle.read()
    except OSError as error:
        raise RelevanceScreeningEntryStoreError(
            "Relevance entry Artifact cannot be read"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=RelevanceScreeningEntryStoreError,
        invalid_json_message="Relevance entry Artifact is invalid JSON",
        sensitive_field_message="Relevance entry Artifact contains a credential field",
        nesting_message="Relevance entry Artifact nesting is unsafe",
    )


def _validate_schema(payload: dict[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise RelevanceScreeningEntryStoreError(
            f"Relevance entry Artifact failed Schema validation: {path.name}"
        ) from error


def _validate_task_id(value: str) -> None:
    if not _TASK_ID_PATTERN.fullmatch(value):
        raise RelevanceScreeningEntryStoreError("Invalid Relevance entry task_id")


def _validate_entry_id(value: str) -> None:
    if not _ENTRY_ID_PATTERN.fullmatch(value):
        raise RelevanceScreeningEntryStoreError("Invalid Relevance entry ID")
