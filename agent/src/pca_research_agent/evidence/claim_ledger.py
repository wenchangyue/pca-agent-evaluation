"""Immutable, append-only task ClaimLedger snapshots."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.domain_appraisal import (
    _canonical_json_bytes,
    _read_json_object,
    _reference_from_dict,
    _reference_to_dict,
    _reject_credentials,
    _sha256,
    _write_private,
)
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_RECORD_PATTERN = re.compile(r"^claim_record_[0-9a-f]{16}$")
_SNAPSHOT_PATTERN = re.compile(r"^ledger_snapshot_([0-9]{6})_([0-9a-f]{16})$")
_ANALYSIS_SOURCE_TYPES = (
    "analysis_stage_manifest",
    "analysis_stage_artifact_index",
    "analysis_scientific_review",
    "analysis_final_manifest",
    "analysis_final_artifact_index",
    "analysis_report",
    "analysis_report_manifest",
)
_LEDGER_LOCK_REGISTRY_GUARD = threading.Lock()
_LEDGER_LOCK_REGISTRY: dict[str, threading.RLock] = {}
_LEDGER_LOCK_LOCAL = threading.local()
_INFERENCE_SOURCE_TYPES = (
    "combined_research_report_manifest",
    "combined_research_report",
    "claim_ledger_snapshot",
)


class ClaimLedgerError(RuntimeError):
    """Raised when the task ClaimLedger cannot be trusted or extended."""


class ClaimLedgerStore:
    """Validate and append immutable cumulative ClaimLedger snapshots."""

    def __init__(self, root: Path) -> None:
        self._root = root.expanduser().resolve()

    @property
    def root(self) -> Path:
        return self._root

    @contextmanager
    def locked_chain(self, *, task_id: str) -> Iterator[None]:
        """Block ClaimLedger appenders while a caller freezes the latest chain."""

        self._validate_task(task_id)
        directory = self._ledger_directory(task_id)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with _ClaimLedgerLock(directory / ".append.lock"):
            yield

    def append(
        self,
        *,
        task_id: str,
        entry: Mapping[str, Any],
    ) -> tuple[dict[str, Any], EvidenceArtifactReference]:
        self._validate_task(task_id)
        if entry.get("task_id") != task_id or not _RECORD_PATTERN.fullmatch(
            str(entry.get("record_id", ""))
        ):
            raise ClaimLedgerError("ClaimLedger entry identity differs from the task")
        _validate_entry(entry, task_id=task_id)
        self._verify_abstract_sources(task_id, [entry])
        directory = self._ledger_directory(task_id)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.locked_chain(task_id=task_id):
            snapshots = self._load_chain_unlocked(task_id)
            for snapshot, _ in snapshots:
                for existing in snapshot["entries"]:
                    same_record = existing["record_id"] == entry["record_id"]
                    same_source = _same_source(existing, entry)
                    if same_record or same_source:
                        if existing != dict(entry):
                            raise EvidenceArtifactIntegrityError(
                                "Existing ClaimLedger record or source "
                                "differs from the proposed immutable content"
                            )
                        return snapshots[-1]
            previous_snapshot = _reference_to_dict(snapshots[-1][1]) if snapshots else None
            entries = [*snapshots[-1][0]["entries"], dict(entry)] if snapshots else [dict(entry)]
            version = len(snapshots) + 1
            snapshot = {
                "schema_version": _snapshot_schema_version(entries),
                "ledger_id": _ledger_id(task_id),
                "snapshot_id": "",
                "task_id": task_id,
                "version": version,
                "previous_snapshot": previous_snapshot,
                "created_at_utc": entry["admitted_at_utc"],
                "entries": entries,
            }
            snapshot["snapshot_id"] = _snapshot_id(version, snapshot)
            _validate_snapshot(snapshot, task_id=task_id)
            reference = self._persist_snapshot(task_id, snapshot)
            verified = self._load_chain_unlocked(task_id)
            if (
                len(verified) != version
                or verified[-1][0] != snapshot
                or verified[-1][1] != reference
            ):
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger append did not produce a valid immutable chain"
                )
            return snapshot, reference

    def append_many(
        self,
        *,
        task_id: str,
        entries: list[Mapping[str, Any]],
        expected_latest_reference: EvidenceArtifactReference | None,
    ) -> tuple[dict[str, Any], EvidenceArtifactReference]:
        """Atomically append a related record batch to one new snapshot."""
        self._validate_task(task_id)
        if not entries:
            raise ClaimLedgerError("ClaimLedger batch cannot be empty")
        normalized = [dict(entry) for entry in entries]
        admitted_at = {entry.get("admitted_at_utc") for entry in normalized}
        if len(admitted_at) != 1:
            raise ClaimLedgerError("ClaimLedger batch records must share one admission timestamp")
        for entry in normalized:
            if entry.get("task_id") != task_id or not _RECORD_PATTERN.fullmatch(
                str(entry.get("record_id", ""))
            ):
                raise ClaimLedgerError("ClaimLedger batch entry identity differs from the task")
            _validate_entry(entry, task_id=task_id)
        if len({entry["record_id"] for entry in normalized}) != len(normalized):
            raise ClaimLedgerError("ClaimLedger batch record IDs are not unique")
        for index, entry in enumerate(normalized):
            if any(_same_source(entry, other) for other in normalized[index + 1 :]):
                raise ClaimLedgerError("ClaimLedger batch contains a duplicate typed source")
        self._verify_abstract_sources(task_id, normalized)

        directory = self._ledger_directory(task_id)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.locked_chain(task_id=task_id):
            snapshots = self._load_chain_unlocked(task_id)
            if not snapshots and expected_latest_reference is not None:
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger advanced after the source snapshot was selected"
                )
            current_reference = snapshots[-1][1] if snapshots else None
            if current_reference != expected_latest_reference:
                expected_previous = (_reference_to_dict(expected_latest_reference)
                                     if expected_latest_reference is not None else None)
                recovered = [
                    (snapshot, reference)
                    for snapshot, reference in snapshots
                    if snapshot["previous_snapshot"] == expected_previous
                    and snapshot["entries"][-len(normalized) :] == normalized
                ]
                if len(recovered) == 1:
                    return recovered[0]
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger advanced after the source snapshot was selected"
                )
            existing_matches: list[bool] = []
            for entry in normalized:
                matches = [
                    existing
                    for existing in (snapshots[-1][0]["entries"] if snapshots else [])
                    if existing["record_id"] == entry["record_id"] or _same_source(existing, entry)
                ]
                if len(matches) > 1 or (matches and matches[0] != entry):
                    raise EvidenceArtifactIntegrityError(
                        "Existing ClaimLedger record or source differs from the "
                        "proposed immutable batch content"
                    )
                existing_matches.append(bool(matches))
            if all(existing_matches):
                return snapshots[-1]
            if any(existing_matches):
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger contains only part of the proposed atomic batch"
                )

            previous_entries = snapshots[-1][0]["entries"] if snapshots else []
            previous_reference = snapshots[-1][1] if snapshots else None
            combined_entries = [*previous_entries, *normalized]
            version = len(snapshots) + 1
            snapshot = {
                "schema_version": _snapshot_schema_version(combined_entries),
                "ledger_id": _ledger_id(task_id),
                "snapshot_id": "",
                "task_id": task_id,
                "version": version,
                "previous_snapshot": (_reference_to_dict(previous_reference) if previous_reference is not None else None),
                "created_at_utc": normalized[0]["admitted_at_utc"],
                "entries": combined_entries,
            }
            snapshot["snapshot_id"] = _snapshot_id(version, snapshot)
            _validate_snapshot(snapshot, task_id=task_id)
            reference = self._persist_snapshot(task_id, snapshot)
            verified = self._load_chain_unlocked(task_id)
            if (
                len(verified) != version
                or verified[-1][0] != snapshot
                or verified[-1][1] != reference
            ):
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger atomic batch did not produce a valid chain"
                )
            return snapshot, reference

    def latest(
        self,
        *,
        task_id: str,
    ) -> tuple[dict[str, Any], EvidenceArtifactReference] | None:
        self._validate_task(task_id)
        snapshots = self._load_chain_unlocked(task_id)
        return snapshots[-1] if snapshots else None

    def verify_reference(
        self,
        reference: EvidenceArtifactReference,
    ) -> Path:
        if reference.artifact_type != "claim_ledger_snapshot":
            raise EvidenceArtifactIntegrityError("Unexpected ClaimLedger Artifact type")
        target = self.resolve(reference.relative_path)
        if not target.is_file():
            raise EvidenceArtifactIntegrityError("ClaimLedger snapshot is missing")
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError("ClaimLedger snapshot integrity failed")
        return target

    def load_reference(
        self,
        reference: EvidenceArtifactReference,
    ) -> dict[str, Any]:
        path = self.verify_reference(reference)
        snapshot = _read_json_object(path)
        task_id = str(snapshot.get("task_id", ""))
        self._validate_task(task_id)
        _validate_snapshot(snapshot, task_id=task_id)
        if snapshot["schema_version"] in {"1.1.0", "1.2.0"}:
            matches = [stored for stored, ref in self._load_chain_unlocked(task_id) if ref == reference]
            if len(matches) != 1 or matches[0] != snapshot:
                raise EvidenceArtifactIntegrityError("Abstract snapshot is not a verified native ledger member")
        return snapshot

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError("ClaimLedger Artifact path must be relative")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError("ClaimLedger Artifact path escapes run root")
        return resolved

    def _load_chain_unlocked(
        self,
        task_id: str,
    ) -> list[tuple[dict[str, Any], EvidenceArtifactReference]]:
        versions = self._ledger_directory(task_id) / "versions"
        if not versions.exists():
            return []
        candidates: list[tuple[int, Path]] = []
        for directory in versions.iterdir():
            match = _SNAPSHOT_PATTERN.fullmatch(directory.name)
            if not directory.is_dir() or match is None:
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger versions contain an unexpected path"
                )
            candidates.append((int(match.group(1)), directory))
        candidates.sort()
        result: list[tuple[dict[str, Any], EvidenceArtifactReference]] = []
        previous: dict[str, Any] | None = None
        previous_reference: EvidenceArtifactReference | None = None
        for expected_version, (version, directory) in enumerate(
            candidates,
            start=1,
        ):
            path = directory / "claim_ledger_snapshot.json"
            snapshot = _read_json_object(path)
            _validate_snapshot(snapshot, task_id=task_id)
            if (
                version != expected_version
                or snapshot["version"] != expected_version
                or directory.name != snapshot["snapshot_id"]
            ):
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger version identity or sequence is invalid"
                )
            expected_previous = (
                _reference_to_dict(previous_reference) if previous_reference is not None else None
            )
            if snapshot["previous_snapshot"] != expected_previous:
                raise EvidenceArtifactIntegrityError(
                    "ClaimLedger previous-snapshot binding is invalid"
                )
            if previous is not None:
                previous_entries = previous["entries"]
                if (
                    len(snapshot["entries"]) <= len(previous_entries)
                    or snapshot["entries"][: len(previous_entries)] != previous_entries
                ):
                    raise EvidenceArtifactIntegrityError(
                        "ClaimLedger cumulative history was rewritten"
                    )
            reference = self._reference(
                path,
                artifact_type="claim_ledger_snapshot",
            )
            if previous_reference is not None:
                self.verify_reference(previous_reference)
            result.append((snapshot, reference))
            previous = snapshot
            previous_reference = reference
        if result:
            self._verify_abstract_sources(task_id, result[-1][0]["entries"])
        return result

    def _verify_abstract_sources(self, task_id, entries):
        if any(e["claim_record_type"] == "ABSTRACT_DIRECTION_ASSESSMENT" for e in entries):
            from pca_research_agent.reporting.abstract_claim_admission import (
                verify_abstract_entries_against_sources,
            )

            verify_abstract_entries_against_sources(runs_root=self._root, task_id=task_id, entries=entries)

    def _persist_snapshot(
        self,
        task_id: str,
        snapshot: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        final_directory = (
            self._ledger_directory(task_id) / "versions" / str(snapshot["snapshot_id"])
        )
        target = final_directory / "claim_ledger_snapshot.json"
        content = _canonical_json_bytes(snapshot)
        _reject_credentials(content)
        if final_directory.exists():
            if not target.is_file() or target.read_bytes() != content:
                raise EvidenceArtifactIntegrityError(
                    "Existing ClaimLedger snapshot differs from immutable content"
                )
            return self._reference(
                target,
                artifact_type="claim_ledger_snapshot",
            )
        final_directory.parent.mkdir(
            parents=True,
            exist_ok=True,
            mode=0o700,
        )
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{snapshot['snapshot_id']}.",
                dir=final_directory.parent,
            )
        )
        os.chmod(staging, 0o700)
        try:
            _write_private(staging / target.name, content)
            os.replace(staging, final_directory)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        return self._reference(
            target,
            artifact_type="claim_ledger_snapshot",
        )

    def _reference(
        self,
        target: Path,
        *,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "ClaimLedger Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )

    def _ledger_directory(self, task_id: str) -> Path:
        self._validate_task(task_id)
        return self._root / task_id / "claim_ledger"

    @staticmethod
    def _validate_task(task_id: str) -> None:
        if not _TASK_PATTERN.fullmatch(task_id) or ".." in task_id:
            raise ClaimLedgerError("Invalid ClaimLedger task identity")


class _ClaimLedgerLock:
    """Re-entrant process and thread lock shared by readers and appenders."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: BinaryIO | None = None
        self._thread_lock: threading.RLock | None = None
        self._key = str(path.expanduser().resolve())
        self._nested = False

    def __enter__(self) -> Self:
        with _LEDGER_LOCK_REGISTRY_GUARD:
            self._thread_lock = _LEDGER_LOCK_REGISTRY.setdefault(
                self._key,
                threading.RLock(),
            )
        self._thread_lock.acquire()
        depths = getattr(_LEDGER_LOCK_LOCAL, "depths", None)
        if depths is None:
            depths = {}
            _LEDGER_LOCK_LOCAL.depths = depths
        depth = int(depths.get(self._key, 0))
        depths[self._key] = depth + 1
        if depth > 0:
            self._nested = True
            return self
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
            self._handle = os.fdopen(descriptor, "r+b", closefd=True)
            os.chmod(self._path, 0o600)
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
            return self
        except BaseException:
            if self._handle is not None:
                self._handle.close()
            depths[self._key] = depth
            self._thread_lock.release()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        depths = getattr(_LEDGER_LOCK_LOCAL, "depths", {})
        try:
            if not self._nested and self._handle is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
                self._handle.close()
        finally:
            depth = int(depths.get(self._key, 0))
            if depth <= 1:
                depths.pop(self._key, None)
            else:
                depths[self._key] = depth - 1
            if self._thread_lock is not None:
                self._thread_lock.release()


def _ledger_id(task_id: str) -> str:
    digest = hashlib.sha256(f"{task_id}:claim-ledger".encode()).hexdigest()
    return f"claim_ledger_{digest[:16]}"


def _snapshot_id(
    version: int,
    payload_without_identity: Mapping[str, Any],
) -> str:
    content = json.dumps(
        {
            **payload_without_identity,
            "snapshot_id": None,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    digest = hashlib.sha256(content).hexdigest()[:16]
    return f"ledger_snapshot_{version:06d}_{digest}"


def _validate_snapshot(
    snapshot: Mapping[str, Any],
    *,
    task_id: str,
) -> None:
    _validate_schema(snapshot, _snapshot_schema_file(snapshot["schema_version"]))
    if snapshot["schema_version"] != _snapshot_schema_version(snapshot["entries"]):
        raise ClaimLedgerError("ClaimLedger schema does not match its entry types")
    if (
        snapshot["task_id"] != task_id
        or snapshot["ledger_id"] != _ledger_id(task_id)
        or snapshot["snapshot_id"] != _snapshot_id(int(snapshot["version"]), snapshot)
        or len({entry["record_id"] for entry in snapshot["entries"]}) != len(snapshot["entries"])
    ):
        raise EvidenceArtifactIntegrityError(
            "ClaimLedger snapshot identity or record uniqueness is invalid"
        )
    for entry in snapshot["entries"]:
        _validate_entry(entry, task_id=task_id)


def _validate_entry(
    entry: Mapping[str, Any],
    *,
    task_id: str,
) -> None:
    wrapper = {
        "schema_version": _snapshot_schema_version([entry]),
        "ledger_id": _ledger_id(task_id),
        "snapshot_id": "ledger_snapshot_000001_0000000000000000",
        "task_id": task_id,
        "version": 1,
        "previous_snapshot": None,
        "created_at_utc": entry.get("admitted_at_utc"),
        "entries": [dict(entry)],
    }
    _validate_schema(wrapper, _snapshot_schema_file(wrapper["schema_version"]))
    if (
        entry["task_id"] != task_id
        or entry["revision"] != 1
        or entry["status"] != "ACTIVE"
        or not entry["association_only"]
        or entry["causal_conclusion_authorized"]
        or entry["clinical_utility_authorized"]
        or entry["clinical_recommendation_authorized"]
    ):
        raise ClaimLedgerError("ClaimLedger entry violates the fixed scientific boundary")
    claim_record_type = entry["claim_record_type"]
    if claim_record_type == "ABSTRACT_DIRECTION_ASSESSMENT":
        from pca_research_agent.reporting.abstract_claim_admission import validate_abstract_entry

        validate_abstract_entry(entry)
    elif claim_record_type in {"SOURCE_EVIDENCE", "UNANSWERED"}:
        source_types = tuple(
            _reference_from_dict(raw).artifact_type for raw in entry["source_artifacts"]
        )
        if source_types != ("evidence_certainty_manifest",):
            raise ClaimLedgerError("ClaimLedger source must be one certainty manifest")
    elif claim_record_type == "ANALYSIS_RESULT":
        source_types = tuple(
            _reference_from_dict(raw).artifact_type for raw in entry["source_artifacts"]
        )
        if source_types != _ANALYSIS_SOURCE_TYPES:
            raise ClaimLedgerError("ANALYSIS_RESULT source bundle is incomplete or reordered")
        if (
            not entry["statement"]
            or not entry["claim_boundary"]
            or not entry["limitations"]
            or entry["primary_result"].get("result_role") != "PRIMARY"
            or any(
                item.get("result_role") not in {"SENSITIVITY", "DESCRIPTIVE"}
                for item in entry["secondary_results"]
            )
        ):
            raise ClaimLedgerError(
                "ANALYSIS_RESULT entry violates result-role or disclosure boundaries"
            )
    elif claim_record_type in {"INFERENCE", "HYPOTHESIS"}:
        source_types = tuple(
            _reference_from_dict(raw).artifact_type for raw in entry["source_artifacts"]
        )
        if source_types != _INFERENCE_SOURCE_TYPES:
            raise ClaimLedgerError("Inference source bundle is incomplete or reordered")
        if (
            not entry["statement"]
            or not entry["source_statements"]
            or not entry["source_scope_content_units"]
            or not entry["source_conflict_context_content_units"]
            or not entry["source_limitation_content_units"]
            or not entry["source_boundary_content_units"]
            or not entry["limitations"]
            or not entry["falsification_conditions"]
            or entry["scope_relation"] != "INTERSECTION_OR_NARROWER"
        ):
            raise ClaimLedgerError("Inference or hypothesis entry lacks required source boundaries")
        if claim_record_type == "INFERENCE" and (
            entry["source_object_type"] != "AGENT_DERIVED_INFERENCE"
            or entry["claim_strength"] != "ASSOCIATION_LEVEL"
        ):
            raise ClaimLedgerError("INFERENCE entry exceeds association level")
        if claim_record_type == "HYPOTHESIS" and (
            entry["source_object_type"] != "TESTABLE_HYPOTHESIS"
            or entry["hypothesis_status"] != "UNTESTED"
            or not entry["testable_prediction"]
            or not entry["validation_plan"]
        ):
            raise ClaimLedgerError("HYPOTHESIS entry is not testable and untested")
    else:
        raise ClaimLedgerError("Unsupported ClaimLedger record type")


def _same_source(
    existing: Mapping[str, Any],
    proposed: Mapping[str, Any],
) -> bool:
    if existing.get("claim_record_type") != proposed.get("claim_record_type"):
        return False
    if proposed.get("claim_record_type") == "ABSTRACT_DIRECTION_ASSESSMENT":
        keys = ("plan_id", "question_node_id", "claim_id", "pmid", "source_direction_workflow_id")
        return all(existing.get(key) == proposed.get(key) for key in keys)
    if proposed.get("claim_record_type") == "ANALYSIS_RESULT":
        return (
            existing.get("source_analysis_id") == proposed.get("source_analysis_id")
            and existing.get("source_analysis_workflow_id")
            == proposed.get("source_analysis_workflow_id")
            and existing.get("source_analysis_workflow_version")
            == proposed.get("source_analysis_workflow_version")
        )
    if proposed.get("claim_record_type") in {"INFERENCE", "HYPOTHESIS"}:
        return (
            existing.get("pair_id") == proposed.get("pair_id")
            and existing.get("source_report_id") == proposed.get("source_report_id")
            and existing.get("source_report_workflow_id")
            == proposed.get("source_report_workflow_id")
            and existing.get("source_report_assembly_id")
            == proposed.get("source_report_assembly_id")
        )
    return existing.get("source_certainty_workflow_id") == proposed.get(
        "source_certainty_workflow_id"
    ) and existing.get("source_certainty_id") == proposed.get("source_certainty_id")


def _validate_schema(
    payload: Mapping[str, Any],
    schema_name: str,
) -> None:
    project_root = resource_root()
    try:
        schema = json.loads((project_root / "schemas" / schema_name).read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ClaimLedgerError(f"ClaimLedger payload failed {schema_name}") from error


def _snapshot_schema_version(entries):
    if any(e.get("claim_record_type") == "ABSTRACT_DIRECTION_ASSESSMENT"
           and e.get("schema_version") == "1.2.0" for e in entries):
        return "1.2.0"
    return ("1.1.0" if any(e.get("claim_record_type") == "ABSTRACT_DIRECTION_ASSESSMENT" for e in entries)
            else "1.0.0")


def _snapshot_schema_file(version):
    if version not in {"1.0.0", "1.1.0", "1.2.0"}:
        raise ClaimLedgerError("Unsupported ClaimLedger schema version")
    if version == "1.2.0":
        return "claim_ledger_snapshot_v1_2.schema.json"
    return "claim_ledger_snapshot_v1_1.schema.json" if version == "1.1.0" else "claim_ledger_snapshot.schema.json"
