"""Immutable persistence for ResearchPlanGraph artifacts."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Self

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.artifacts import TASK_ID_PATTERN
from pca_research_agent.planning.models import (
    ResearchPlanGraph,
    derive_evidence_plan_v5_id,
    derive_revision_plan_id,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.replan_authorization import (
    ReplanAuthorizationError,
    validate_replan_authorization_record,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

PLAN_ID_PATTERN = re.compile(r"^plan_[0-9a-f]{16}$")
_LINEAGE_LOCK_REGISTRY_GUARD = threading.Lock()
_LINEAGE_LOCK_REGISTRY: dict[str, threading.RLock] = {}
_LINEAGE_LOCK_LOCAL = threading.local()


class ResearchPlanStoreError(RuntimeError):
    """Raised when a plan cannot be safely persisted or loaded."""


class ResearchPlanStore:
    def __init__(self, runs_root: Path) -> None:
        self._runs_root = runs_root.expanduser().resolve()

    def persist(self, plan: ResearchPlanGraph) -> dict[str, object]:
        _validate_identity(plan.task_id, plan.plan_id)
        if plan.schema_version in {"5.0.0", "6.0.0", "6.1.0"}:
            _prepare_v5_write_directories(self._runs_root, plan.task_id)
        with self.lineage_lock(task_id=plan.task_id):
            self.validate_in_memory(plan)
            if plan.schema_version in {"5.0.0", "6.0.0", "6.1.0"}:
                _validate_v5_write_directories(self._runs_root, plan.task_id)
            if plan.schema_version == "4.0.0":
                if plan.parent_plan_id is None:
                    raise ResearchPlanStoreError("Plan v4 has no parent plan")
                parent = self.load(
                    task_id=plan.task_id,
                    plan_id=plan.parent_plan_id,
                )
                if parent.plan_version != plan.parent_plan_version:
                    raise ResearchPlanStoreError(
                        "Plan v4 parent version differs from its exact source"
                    )
                if self.children(
                    task_id=plan.task_id,
                    plan_id=plan.parent_plan_id,
                ):
                    raise ResearchPlanStoreError("Plan v4 parent already has a child version")
                self._validate_authorization_artifacts(plan)
            if plan.schema_version == "3.0.0":
                if plan.parent_plan_id is None:
                    raise ResearchPlanStoreError("Plan v3 has no parent plan")
                if self.children(
                    task_id=plan.task_id,
                    plan_id=plan.parent_plan_id,
                ):
                    raise ResearchPlanStoreError("Plan v3 parent already has a child version")
                from pca_research_agent.planning.runtime import (
                    PlanExecutionError,
                    PlanExecutionStore,
                )

                try:
                    PlanExecutionStore(self._runs_root).validate_plan_revision_for_persistence(plan)
                except PlanExecutionError as error:
                    raise ResearchPlanStoreError(str(error)) from error
            target = self._bundle(plan.task_id, plan.plan_id)
            if target.exists():
                if plan.schema_version in {"5.0.0", "6.0.0", "6.1.0"}:
                    current = self.load(task_id=plan.task_id, plan_id=plan.plan_id)
                    if current.to_dict() == plan.to_dict():
                        plan_path = target / "research_plan_graph.json"
                        return {
                            "plan": plan.to_dict(),
                            "artifact": {
                                "artifact_type": "research_plan_graph",
                                "relative_path": plan_path.relative_to(self._runs_root).as_posix(),
                                "sha256": _sha256_file(plan_path),
                                "byte_size": plan_path.stat().st_size,
                                "media_type": "application/json",
                            },
                        }
                raise ResearchPlanStoreError(f"Research plan already exists: {target}")
            content = _canonical_json_bytes(plan.to_dict())
            plan_path = target / "research_plan_graph.json"
            created_at = datetime.now(UTC).isoformat()
            reference = {
                "artifact_type": "research_plan_graph",
                "relative_path": plan_path.relative_to(self._runs_root).as_posix(),
                "sha256": hashlib.sha256(content).hexdigest(),
                "byte_size": len(content),
                "media_type": "application/json",
            }
            index = {
                "schema_version": "1.0.0",
                "task_id": plan.task_id,
                "plan_id": plan.plan_id,
                "created_at_utc": created_at,
                "files": [reference],
            }
            index_content = _canonical_json_bytes(index)
            plans_root = self._plans_root(plan.task_id)
            staging = Path(tempfile.mkdtemp(prefix=".plan_staging_", dir=plans_root))
            os.chmod(staging, 0o700)
            try:
                _write_private(
                    staging / "research_plan_graph.json",
                    content,
                )
                _write_private(
                    staging / "artifact_index.json",
                    index_content,
                )
                _fsync_directory(staging)
                if (staging / "research_plan_graph.json").read_bytes() != content or (
                    staging / "artifact_index.json"
                ).read_bytes() != index_content:
                    raise ResearchPlanStoreError(
                        "Staged ResearchPlanGraph differs before publication"
                    )
                os.rename(staging, target)
                _fsync_directory(plans_root)
            except ResearchPlanStoreError:
                raise
            except OSError as error:
                if target.exists():
                    raise ResearchPlanStoreError(
                        f"Research plan already exists: {target}"
                    ) from error
                raise ResearchPlanStoreError(
                    "Cannot atomically persist ResearchPlanGraph"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
            return {
                "plan": plan.to_dict(),
                "artifact": reference,
            }

    def load(self, *, task_id: str, plan_id: str) -> ResearchPlanGraph:
        _validate_identity(task_id, plan_id)
        target = self._bundle(task_id, plan_id)
        plan_path = target / "research_plan_graph.json"
        index_path = target / "artifact_index.json"
        try:
            payload = json.loads(plan_path.read_text(encoding="utf-8"))
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ResearchPlanStoreError("Cannot read persisted ResearchPlanGraph") from error
        if not isinstance(payload, dict) or not isinstance(index, dict):
            raise ResearchPlanStoreError("Persisted plan files must contain JSON objects")
        if payload.get("schema_version") in {"5.0.0", "6.0.0", "6.1.0"}:
            _validate_v5_bundle_files(
                runs_root=self._runs_root,
                task_id=task_id,
                plan_id=plan_id,
                payload=payload,
                index=index,
            )
        files = index.get("files")
        if not isinstance(files, list) or len(files) != 1:
            raise ResearchPlanStoreError("Research plan artifact index is invalid")
        reference = files[0]
        if (
            not isinstance(reference, dict)
            or reference.get("relative_path") != plan_path.relative_to(self._runs_root).as_posix()
            or reference.get("byte_size") != plan_path.stat().st_size
            or reference.get("sha256") != _sha256_file(plan_path)
        ):
            raise ResearchPlanStoreError("Research plan Artifact failed integrity check")
        plan = ResearchPlanGraph.from_dict(payload)
        if plan.task_id != task_id or plan.plan_id != plan_id:
            raise ResearchPlanStoreError("Research plan identity does not match its path")
        _validate_plan_schema(plan)
        _validate_plan_semantics(plan)
        _validate_revision_identity(plan)
        _validate_replan_authorization_binding(plan)
        self._validate_authorization_artifacts(plan)
        if plan.schema_version == "5.0.0":
            _validate_current_evidence_plan_v5(self._runs_root, plan)
        if plan.schema_version in {"6.0.0", "6.1.0"}:
            _validate_current_task_plan_v6(self._runs_root, plan)
        return plan

    def artifact_reference(self, *, task_id: str, plan_id: str) -> dict[str, object]:
        """Return the integrity-checked primary Artifact for one persisted plan."""

        _, artifact = self.load_with_artifact(task_id=task_id, plan_id=plan_id)
        return artifact

    def load_with_artifact(
        self,
        *,
        task_id: str,
        plan_id: str,
    ) -> tuple[ResearchPlanGraph, dict[str, object]]:
        """Return one current-valid Plan and Artifact with a single replay."""

        plan = self.load(task_id=task_id, plan_id=plan_id)
        plan_path = self._bundle(task_id, plan_id) / "research_plan_graph.json"
        artifact = {
            "artifact_type": "research_plan_graph",
            "relative_path": plan_path.relative_to(self._runs_root).as_posix(),
            "sha256": _sha256_file(plan_path),
            "byte_size": plan_path.stat().st_size,
            "media_type": "application/json",
        }
        return plan, artifact

    def validate_in_memory(self, plan: ResearchPlanGraph) -> None:
        """Validate an in-memory Plan exactly as Store admission, without writing."""

        _validate_identity(plan.task_id, plan.plan_id)
        _validate_plan_schema(plan)
        _validate_plan_semantics(plan)
        _validate_revision_identity(plan)
        _validate_replan_authorization_binding(plan)
        if plan.schema_version == "5.0.0":
            _validate_current_evidence_plan_v5(self._runs_root, plan)
        if plan.schema_version in {"6.0.0", "6.1.0"}:
            _validate_current_task_plan_v6(self._runs_root, plan)

    def plans(self, *, task_id: str) -> tuple[ResearchPlanGraph, ...]:
        """Enumerate Analysis lineages; v5/v6 literature roots use exact load APIs."""

        _validate_task_id(task_id)
        plans_root = self._plans_root(task_id)
        if not plans_root.exists():
            return ()
        plans: list[ResearchPlanGraph] = []
        try:
            directories = sorted(
                path
                for path in plans_root.iterdir()
                if path.is_dir() and PLAN_ID_PATTERN.fullmatch(path.name)
            )
        except OSError as error:
            raise ResearchPlanStoreError("Cannot enumerate ResearchPlanGraphs") from error
        for path in directories:
            if _declared_plan_schema_version(path) in {"5.0.0", "6.0.0", "6.1.0"}:
                continue
            plans.append(self.load(task_id=task_id, plan_id=path.name))
        return tuple(sorted(plans, key=lambda item: (item.plan_version, item.plan_id)))

    def children(
        self,
        *,
        task_id: str,
        plan_id: str,
    ) -> tuple[ResearchPlanGraph, ...]:
        _validate_identity(task_id, plan_id)
        return tuple(plan for plan in self.plans(task_id=task_id) if plan.parent_plan_id == plan_id)

    def is_superseded(self, *, task_id: str, plan_id: str) -> bool:
        return bool(self.children(task_id=task_id, plan_id=plan_id))

    def lineage_lock(self, *, task_id: str) -> _LineageLock:
        _validate_task_id(task_id)
        return _LineageLock(self._plans_root(task_id) / ".lineage.lock")

    def lineage_read_lock(self, *, task_id: str) -> _LineageLock:
        """Open the existing lineage lock in shared mode without creating state."""

        _validate_task_id(task_id)
        return _LineageLock(
            self._plans_root(task_id) / ".lineage.lock",
            read_only=True,
        )

    def _bundle(self, task_id: str, plan_id: str) -> Path:
        target = (self._runs_root / task_id / "plans" / plan_id).resolve()
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise ResearchPlanStoreError("Research plan path escapes runs root") from error
        return target

    def _plans_root(self, task_id: str) -> Path:
        target = (self._runs_root / task_id / "plans").resolve()
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise ResearchPlanStoreError("Research plan path escapes runs root") from error
        return target

    def _validate_authorization_artifacts(self, plan: ResearchPlanGraph) -> None:
        if plan.schema_version != "4.0.0":
            return
        authorization = plan.replan_authorization
        if authorization is None:
            raise ResearchPlanStoreError("Plan v4 has no replan authorization")
        fields = (
            "source_plan_artifact",
            "candidate_artifact",
            "candidate_artifact_index_artifact",
            "review_packet_artifact",
            "review_artifact",
            "review_artifact_index_artifact",
            "decision_artifact",
            "decision_artifact_index_artifact",
        )
        for field in fields:
            reference = authorization[field]
            relative = Path(str(reference["relative_path"]))
            if relative.is_absolute() or ".." in relative.parts:
                raise ResearchPlanStoreError("Replan authorization Artifact path is unsafe")
            raw_path = self._runs_root / relative
            try:
                current = self._runs_root
                parts = relative.parts
                for index, part in enumerate(parts):
                    current /= part
                    component = current.lstat()
                    final = index == len(parts) - 1
                    if (
                        stat.S_ISLNK(component.st_mode)
                        or component.st_mode & 0o077
                        or (final and not stat.S_ISREG(component.st_mode))
                        or (not final and not stat.S_ISDIR(component.st_mode))
                    ):
                        raise ResearchPlanStoreError(
                            "Replan authorization Artifact is absent or unsafe"
                        )
                resolved = raw_path.resolve(strict=True)
                resolved.relative_to(self._runs_root)
                descriptor = os.open(
                    raw_path,
                    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                )
            except (OSError, ValueError) as error:
                raise ResearchPlanStoreError(
                    "Replan authorization Artifact is absent or unsafe"
                ) from error
            try:
                with os.fdopen(descriptor, "rb", closefd=True) as handle:
                    info = os.fstat(handle.fileno())
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
            except OSError as error:
                raise ResearchPlanStoreError(
                    "Replan authorization Artifact is absent or unsafe"
                ) from error
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_mode & 0o077
                or info.st_size != reference["byte_size"]
                or digest.hexdigest() != reference["sha256"]
            ):
                raise ResearchPlanStoreError("Replan authorization Artifact failed integrity check")


def _validate_identity(task_id: str, plan_id: str) -> None:
    _validate_task_id(task_id)
    if not PLAN_ID_PATTERN.fullmatch(plan_id):
        raise ResearchPlanStoreError("Invalid plan_id: expected plan_ followed by 16 lowercase hexadecimal characters; copy plan_id returned by planning")


def _validate_task_id(task_id: str) -> None:
    if not TASK_ID_PATTERN.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
        raise ResearchPlanStoreError("Invalid task_id: expected 1-80 characters, starting with a letter or digit, followed by letters, digits, dot, underscore or hyphen; no consecutive dots")


class _LineageLock:
    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self._path = path
        self._read_only = read_only
        self._handle: BinaryIO | None = None
        self._thread_lock: threading.RLock | None = None
        self._key = str(path.expanduser().resolve())
        self._nested = False

    def __enter__(self) -> Self:
        with _LINEAGE_LOCK_REGISTRY_GUARD:
            self._thread_lock = _LINEAGE_LOCK_REGISTRY.setdefault(
                self._key,
                threading.RLock(),
            )
        self._thread_lock.acquire()
        depths = getattr(_LINEAGE_LOCK_LOCAL, "depths", None)
        if depths is None:
            depths = {}
            _LINEAGE_LOCK_LOCAL.depths = depths
        modes = getattr(_LINEAGE_LOCK_LOCAL, "modes", None)
        if modes is None:
            modes = {}
            _LINEAGE_LOCK_LOCAL.modes = modes
        depth = int(depths.get(self._key, 0))
        if depth > 0:
            if bool(modes.get(self._key, False)) and not self._read_only:
                self._thread_lock.release()
                raise ResearchPlanStoreError(
                    "Cannot acquire an exclusive lineage lock inside a shared hold"
                )
            depths[self._key] = depth + 1
            self._nested = True
            return self
        depths[self._key] = 1
        modes[self._key] = self._read_only
        try:
            if self._read_only:
                try:
                    info = self._path.lstat()
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or stat.S_ISLNK(info.st_mode)
                        or info.st_nlink != 1
                        or info.st_mode & 0o077
                    ):
                        raise ResearchPlanStoreError(
                            "Research plan lineage lock is absent or unsafe"
                        )
                    descriptor = os.open(
                        self._path,
                        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                    )
                except OSError as error:
                    raise ResearchPlanStoreError(
                        "Research plan lineage lock is absent or unsafe"
                    ) from error
                self._handle = os.fdopen(descriptor, "rb", closefd=True)
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_SH)
            else:
                self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                descriptor = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
                self._handle = os.fdopen(descriptor, "r+b", closefd=True)
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
            return self
        except BaseException:
            if self._handle is not None:
                self._handle.close()
            depths.pop(self._key, None)
            modes.pop(self._key, None)
            self._thread_lock.release()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        depths = getattr(_LINEAGE_LOCK_LOCAL, "depths", {})
        modes = getattr(_LINEAGE_LOCK_LOCAL, "modes", {})
        try:
            if not self._nested and self._handle is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
                self._handle.close()
        finally:
            depth = int(depths.get(self._key, 0))
            if depth <= 1:
                depths.pop(self._key, None)
                modes.pop(self._key, None)
            else:
                depths[self._key] = depth - 1
            if self._thread_lock is not None:
                self._thread_lock.release()


def _canonical_json_bytes(payload: dict[str, object]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_plan_schema(plan: ResearchPlanGraph) -> None:
    if plan.schema_version in {"1.0.0", "2.0.0"}:
        return
    if plan.schema_version not in {"3.0.0", "4.0.0", "5.0.0", "6.0.0", "6.1.0"}:
        raise ResearchPlanStoreError("Unsupported ResearchPlanGraph schema version")
    schema_path = (
        resource_root()
        / "schemas"
        / {
            "3.0.0": "research_plan_graph_v3.schema.json",
            "4.0.0": "research_plan_graph_v4.schema.json",
            "5.0.0": "research_plan_graph_v5.schema.json",
            "6.0.0": "research_plan_graph_v6.schema.json",
            "6.1.0": "research_plan_graph_v6_1.schema.json",
        }[plan.schema_version]
    )
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(plan.to_dict())
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ResearchPlanStoreError(
            "ResearchPlanGraph does not match its declared schema"
        ) from error


def _validate_revision_identity(plan: ResearchPlanGraph) -> None:
    if plan.schema_version in {"6.0.0", "6.1.0"}:
        from pca_research_agent.planning.task_literature_plan import derive_task_literature_plan_id

        if (plan.plan_id != derive_task_literature_plan_id(plan)
                or plan.plan_series_id != derive_root_plan_series_id(task_id=plan.task_id, root_plan_id=plan.plan_id)):
            raise ResearchPlanStoreError("Task literature plan identity differs from its exact content")
    if plan.schema_version == "5.0.0":
        if plan.plan_id != derive_evidence_plan_v5_id(plan):
            raise ResearchPlanStoreError(
                "ResearchPlanGraph v5 content does not match its immutable plan_id"
            )
        if plan.plan_series_id != derive_root_plan_series_id(
            task_id=plan.task_id,
            root_plan_id=plan.plan_id,
        ):
            raise ResearchPlanStoreError(
                "ResearchPlanGraph v5 plan_series_id differs from its root identity"
            )
    if plan.schema_version in {
        "2.0.0",
        "3.0.0",
        "4.0.0",
    } and plan.plan_id != derive_revision_plan_id(plan):
        raise ResearchPlanStoreError(
            "ResearchPlanGraph content does not match its immutable plan_id"
        )


def _validate_plan_semantics(plan: ResearchPlanGraph) -> None:
    if plan.schema_version not in {"3.0.0", "4.0.0", "5.0.0", "6.0.0", "6.1.0"}:
        return
    node_ids = [node.work_node_id for node in plan.nodes]
    if len(node_ids) != len(set(node_ids)):
        raise ResearchPlanStoreError("ResearchPlanGraph repeats a WorkNode ID")
    known = set(node_ids)
    dependency_pairs: list[tuple[str, str]] = []
    for node in plan.nodes:
        if (
            len(node.dependencies) != len(set(node.dependencies))
            or node.work_node_id in node.dependencies
            or any(dependency not in known for dependency in node.dependencies)
        ):
            raise ResearchPlanStoreError("ResearchPlanGraph WorkNode dependencies are invalid")
        dependency_pairs.extend((dependency, node.work_node_id) for dependency in node.dependencies)
    edge_pairs = [(edge.source, edge.target) for edge in plan.edges]
    if (
        len(edge_pairs) != len(set(edge_pairs))
        or any(source not in known or target not in known for source, target in edge_pairs)
        or set(edge_pairs) != set(dependency_pairs)
    ):
        raise ResearchPlanStoreError("ResearchPlanGraph edges differ from WorkNode dependencies")


def _validate_replan_authorization_binding(plan: ResearchPlanGraph) -> None:
    if plan.schema_version in {"5.0.0", "6.0.0", "6.1.0"}:
        if plan.replan_authorization is not None or plan.evidence_plan_authorization is None:
            raise ResearchPlanStoreError("Plan v5 requires only Evidence Plan authorization")
        return
    if plan.evidence_plan_authorization is not None:
        raise ResearchPlanStoreError(
            "Only ResearchPlanGraph v5 may carry Evidence Plan authorization"
        )
    if plan.schema_version != "4.0.0":
        if plan.replan_authorization is not None:
            raise ResearchPlanStoreError("Only ResearchPlanGraph v4 may carry replan authorization")
        return
    if (
        plan.replan_authorization is None
        or plan.parent_plan_id is None
        or plan.parent_plan_version is None
        or plan.replan_trigger is None
        or plan.replan_reason is None
        or plan.replanned_by is None
        or any(
            value is not None
            for value in (
                plan.delivery_scope_contract_id,
                plan.delivery_scope_version,
                plan.delivery_scope_contract_artifact,
                plan.delivery_scope_approval_id,
                plan.delivery_scope_approval_artifact,
            )
        )
        or plan.inherited_completion_records
    ):
        raise ResearchPlanStoreError("Plan v4 authorization or revision boundary is incomplete")
    try:
        authorization = validate_replan_authorization_record(plan.replan_authorization)
    except ReplanAuthorizationError as error:
        raise ResearchPlanStoreError(str(error)) from error
    if (
        authorization["task_id"] != plan.task_id
        or authorization["source_plan_id"] != plan.parent_plan_id
        or authorization["source_plan_version"] != plan.parent_plan_version
        or authorization["source_last_event_id"] != plan.source_last_event_id
        or authorization["source_work_node_id"] != plan.source_work_node_id
        or authorization["replan_trigger"] != plan.replan_trigger.value
        or authorization["replan_reason"] != plan.replan_reason
        or authorization["researcher_id"] != plan.replanned_by
    ):
        raise ResearchPlanStoreError("Plan v4 fields differ from embedded replan authorization")
    authorized_candidate = replace(
        plan,
        schema_version="1.0.0",
        plan_id=str(authorization["authorized_candidate_plan_id"]),
        plan_version=1,
        plan_series_id=None,
        parent_plan_id=None,
        parent_plan_version=None,
        replan_trigger=None,
        replan_reason=None,
        replanned_by=None,
        source_work_node_id=None,
        source_last_event_id=None,
        change_summary=None,
        replan_authorization=None,
    )
    candidate_content = _canonical_json_bytes(authorized_candidate.to_dict())
    if (
        hashlib.sha256(candidate_content).hexdigest()
        != authorization["authorized_candidate_plan_sha256"]
    ):
        raise ResearchPlanStoreError("Plan v4 body differs from its authorized fresh candidate")


def _validate_current_evidence_plan_v5(
    runs_root: Path,
    plan: ResearchPlanGraph,
) -> None:
    try:
        from pca_research_agent.planning.evidence_plan_v5 import (
            EvidencePlanV5Error,
            validate_current_evidence_plan_v5,
        )

        validate_current_evidence_plan_v5(runs_root, plan)
    except EvidencePlanV5Error as error:
        raise ResearchPlanStoreError(str(error)) from error


def _validate_current_task_plan_v6(runs_root: Path, plan: ResearchPlanGraph) -> None:
    from pca_research_agent.planning.task_literature_plan import (
        validate_current_task_literature_plan,
    )

    try:
        validate_current_task_literature_plan(runs_root, plan)
    except (ValueError, KeyError, TypeError) as error:
        raise ResearchPlanStoreError("Task literature plan sources are invalid") from error


def _validate_v5_write_directories(runs_root: Path, task_id: str) -> None:
    task_root = runs_root / task_id
    plans_root = task_root / "plans"
    for path in (task_root, plans_root):
        try:
            info = path.lstat()
        except OSError as error:
            raise ResearchPlanStoreError(
                "ResearchPlanGraph v5 write directory is absent or unsafe"
            ) from error
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
            raise ResearchPlanStoreError("ResearchPlanGraph v5 write directory is absent or unsafe")


def _validate_v5_bundle_files(
    *,
    runs_root: Path,
    task_id: str,
    plan_id: str,
    payload: dict[str, object],
    index: dict[str, object],
) -> None:
    raw_bundle = runs_root / task_id / "plans" / plan_id
    directory_paths = (
        runs_root / task_id,
        runs_root / task_id / "plans",
        raw_bundle,
    )
    file_payloads = (
        (raw_bundle / "research_plan_graph.json", payload),
        (raw_bundle / "artifact_index.json", index),
    )
    try:
        for path in directory_paths:
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
                raise ResearchPlanStoreError("ResearchPlanGraph v5 bundle directory is unsafe")
        for path, expected_payload in file_payloads:
            info = path.lstat()
            if (
                stat.S_ISLNK(info.st_mode)
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_mode & 0o077
                or path.read_bytes() != _canonical_json_bytes(expected_payload)
            ):
                raise ResearchPlanStoreError(
                    "ResearchPlanGraph v5 bundle file is noncanonical or unsafe"
                )
    except ResearchPlanStoreError:
        raise
    except OSError as error:
        raise ResearchPlanStoreError("ResearchPlanGraph v5 bundle is absent or unsafe") from error
    if (
        index.get("schema_version") != "1.0.0"
        or index.get("task_id") != task_id
        or index.get("plan_id") != plan_id
    ):
        raise ResearchPlanStoreError("ResearchPlanGraph v5 Artifact index identity is invalid")


def _prepare_v5_write_directories(runs_root: Path, task_id: str) -> None:
    task_root = runs_root / task_id
    plans_root = task_root / "plans"
    try:
        task_info = task_root.lstat()
        if (
            stat.S_ISLNK(task_info.st_mode)
            or not stat.S_ISDIR(task_info.st_mode)
            or task_info.st_mode & 0o077
        ):
            raise ResearchPlanStoreError("ResearchPlanGraph v5 task directory is absent or unsafe")
        try:
            plans_root.mkdir(mode=0o700)
        except FileExistsError:
            pass
        plans_info = plans_root.lstat()
        if (
            stat.S_ISLNK(plans_info.st_mode)
            or not stat.S_ISDIR(plans_info.st_mode)
            or plans_info.st_mode & 0o077
        ):
            raise ResearchPlanStoreError("ResearchPlanGraph v5 plans directory is absent or unsafe")
    except ResearchPlanStoreError:
        raise
    except OSError as error:
        raise ResearchPlanStoreError(
            "Cannot prepare private ResearchPlanGraph v5 directories"
        ) from error


def _declared_plan_schema_version(bundle: Path) -> str | None:
    try:
        payload = json.loads((bundle / "research_plan_graph.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return str(payload.get("schema_version")) if isinstance(payload, dict) else None
