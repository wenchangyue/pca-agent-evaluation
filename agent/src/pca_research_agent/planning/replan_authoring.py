"""Prepare and persist provenance-complete inputs for bounded replan authoring."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Self

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.planning.focus import (
    FocusedPlanError,
    focused_plan_runtime_blocking_execution_constraints,
    focused_plan_runtime_eligible_selections,
    research_question_graph_from_payload,
    scientific_review_from_payload,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.planning.models import ReplanTrigger
from pca_research_agent.planning.replan_recommendation import (
    OpenAIReplanRecommendationError,
    ReplanRecommendationSnapshotBuilder,
    replan_denied_authority,
    validate_replan_recommendation_candidate,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.providers import (
    ProviderCallStore,
    ProviderCallStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CALL_ID = re.compile(r"^provider_call_[A-Za-z0-9._-]{1,114}$")
_COMPILATION_ID = re.compile(r"^focused_compilation_[0-9a-f]{16}$")
_READINESS_ID = re.compile(r"^replan_authoring_[0-9a-f]{20}$")
_FORBIDDEN_CHANGE_DOMAINS = (
    "AUTOMATIC_EXPERIMENTAL_APPROVAL",
    "DELIVERY_SCOPE_CHANGE",
    "ENDPOINT_OR_ANALYSIS_UNIT_CHANGE",
    "QUESTION_DEPENDENCY_CHANGE",
    "QUESTION_OR_OBJECT_CHANGE",
    "UNREGISTERED_CAPABILITY",
)
_PACKET_FILENAME = "readiness_packet.json"
_INDEX_FILENAME = "artifact_index.json"
_EXPECTED_FILENAMES = {_PACKET_FILENAME, _INDEX_FILENAME}


class ReplanAuthoringReadinessError(RuntimeError):
    """Raised when bounded authoring inputs cannot be trusted or persisted."""


@dataclass(frozen=True, slots=True)
class ReplanAuthoringReadinessBundle:
    task_id: str
    replan_authoring_readiness_id: str
    packet: dict[str, Any]
    artifact_index: dict[str, Any]
    packet_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class ReplanAuthoringReadinessPacketBuilder:
    """Bind one authoring input to exact recommendation and focused provenance."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        try:
            self._capability_registry = capability_registry or CapabilityRegistry()
            self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
                self._capability_registry
            )
        except ValueError as error:
            raise ReplanAuthoringReadinessError(
                "Cannot initialize replan authoring Registries"
            ) from error

    def build(
        self,
        *,
        task_id: str,
        recommendation_call_id: str,
        source_focused_plan_compilation_id: str,
    ) -> dict[str, Any]:
        _validate_identity(
            task_id,
            recommendation_call_id,
            source_focused_plan_compilation_id,
        )
        try:
            provider_bundle = ProviderCallStore(self._runs_root).load(
                task_id=task_id,
                call_id=recommendation_call_id,
            )
            if (
                provider_bundle.receipt.operation != "replan_recommendation"
                or provider_bundle.receipt.status != "SUCCESS"
            ):
                raise ReplanAuthoringReadinessError(
                    "Authoring requires one successful replan recommendation receipt"
                )
            snapshot = provider_bundle.request.get("input_payload")
            recommendation = provider_bundle.outcome.get("parsed_output")
            if not isinstance(snapshot, Mapping) or not isinstance(
                recommendation,
                Mapping,
            ):
                raise ReplanAuthoringReadinessError(
                    "Replan recommendation receipt lacks structured input or output"
                )
            validated_recommendation = validate_replan_recommendation_candidate(
                snapshot,
                recommendation,
            )
            if validated_recommendation["action"] != "AUTHOR_NEW_PLAN_CANDIDATE":
                raise ReplanAuthoringReadinessError(
                    "Replan recommendation did not select AUTHOR_NEW_PLAN_CANDIDATE"
                )

            current_snapshot = ReplanRecommendationSnapshotBuilder(
                self._runs_root
            ).build(
                task_id=task_id,
                source_plan_id=str(snapshot["source_plan_id"]),
                trigger=ReplanTrigger(str(snapshot["trigger"])),
                reason=str(snapshot["reason"]),
                source_work_node_id=(
                    str(snapshot["source_work_node_id"])
                    if snapshot["source_work_node_id"] is not None
                    else None
                ),
            )
            if dict(snapshot) != current_snapshot:
                raise ReplanAuthoringReadinessError(
                    "Replan recommendation snapshot is stale"
                )

            source_plan = ResearchPlanStore(self._runs_root).load(
                task_id=task_id,
                plan_id=str(snapshot["source_plan_id"]),
            )
            focused_store = FocusedPlanCompilationStore(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            focused_bundle = focused_store.verify_current(
                focused_store.load(
                    task_id=task_id,
                    focused_plan_compilation_id=(
                        source_focused_plan_compilation_id
                    ),
                )
            )
            if (
                source_plan.schema_version != "1.0.0"
                or source_plan.plan_version != 1
                or source_plan.parent_plan_id is not None
                or focused_bundle.result.plan != source_plan
                or focused_bundle.result.manifest.plan_id != source_plan.plan_id
            ):
                raise ReplanAuthoringReadinessError(
                    "v0 bounded authoring requires the exact root focused plan"
                )
            source_plan_artifact = focused_bundle.persisted_plan_artifact
            if source_plan_artifact.get("sha256") != snapshot["source_plan_sha256"]:
                raise ReplanAuthoringReadinessError(
                    "Focused compilation plan Artifact differs from replan snapshot"
                )

            focused_candidate = focused_bundle.result.candidate
            decomposition_bundle = TaskDecompositionBundleStore(
                self._runs_root
            ).load(
                task_id=task_id,
                decomposition_bundle_id=(
                    focused_candidate.source_decomposition_bundle_id
                ),
            )
            graph = research_question_graph_from_payload(
                decomposition_bundle.question_graph
            )
            review = scientific_review_from_payload(
                decomposition_bundle.scientific_review
            )
            retrieval = CapabilityRetriever(self._capability_registry).retrieve(
                graph,
                review,
            )
            runtime_eligible = focused_plan_runtime_eligible_selections(
                retrieval,
                self._workflow_registry,
                research_intent=graph.intent,
                capability_registry=self._capability_registry,
            )
            focused_question_node_ids = {
                node.question_node_id for node in source_plan.nodes
            }
            runtime_eligible = tuple(
                item
                for item in runtime_eligible
                if item["node_id"] in focused_question_node_ids
            )
            if not runtime_eligible:
                execution_constraints = (
                    focused_plan_runtime_blocking_execution_constraints(
                        retrieval,
                        graph.intent,
                        self._workflow_registry,
                        capability_registry=self._capability_registry,
                        question_node_ids=focused_question_node_ids,
                    )
                )
                if execution_constraints:
                    raise ReplanAuthoringReadinessError(
                        "ResearchIntent execution constraints block Runtime "
                        f"authoring: {list(execution_constraints)}"
                    )
                raise ReplanAuthoringReadinessError(
                    "No exact applicable Runtime Capability is available for the "
                    "source focused-plan nodes"
                )
            retrieval_classes = {
                (
                    match.node_id,
                    candidate.capability_id,
                    candidate.version,
                ): candidate.capability_class
                for match in retrieval.node_matches
                for candidate in match.candidates
            }
            descriptors = {
                (item.capability_id, item.version): item
                for item in self._capability_registry.capabilities()
            }
            eligible: list[dict[str, Any]] = []
            for item in runtime_eligible:
                descriptor = descriptors.get(
                    (item["capability_id"], item["version"])
                )
                if descriptor is None:
                    raise ReplanAuthoringReadinessError(
                        "Runtime-eligible Capability is absent from current Registry"
                    )
                expected_class = retrieval_classes.get(
                    (item["node_id"], item["capability_id"], item["version"])
                )
                if expected_class != descriptor.capability_class:
                    raise ReplanAuthoringReadinessError(
                        "Capability class differs between retrieval and Registry"
                    )
                eligible.append(
                    {
                        "node_id": item["node_id"],
                        "capability_class": descriptor.capability_class,
                        "capability_id": descriptor.capability_id,
                        "version": descriptor.version,
                        "maturity": descriptor.maturity.value,
                        "requires_approval": descriptor.maturity.value
                        == "EXPERIMENTAL",
                    }
                )

            base = {
                "schema_version": "1.0.0",
                "task_id": task_id,
                "recommendation_call_id": recommendation_call_id,
                "recommendation_receipt_artifact": dict(
                    provider_bundle.receipt_artifact
                ),
                "replan_snapshot_id": snapshot["replan_snapshot_id"],
                "source_plan_id": source_plan.plan_id,
                "source_plan_version": source_plan.plan_version,
                "source_plan_sha256": snapshot["source_plan_sha256"],
                "source_plan_artifact": dict(source_plan_artifact),
                "source_last_event_id": snapshot["source_last_event_id"],
                "source_work_node_id": snapshot["source_work_node_id"],
                "trigger": snapshot["trigger"],
                "reason": snapshot["reason"],
                "source_focused_plan_compilation_id": (
                    source_focused_plan_compilation_id
                ),
                "source_focused_plan_compilation_artifact": dict(
                    focused_bundle.artifact_index_artifact
                ),
                "source_decomposition_bundle_id": (
                    focused_candidate.source_decomposition_bundle_id
                ),
                "source_decomposition_bundle_artifact": dict(
                    decomposition_bundle.artifact_index_artifact
                ),
                "source_graph_id": focused_candidate.source_graph_id,
                "source_review_id": focused_candidate.source_review_id,
                "source_retrieval_id": retrieval.retrieval_id,
                "registry_version": retrieval.registry_version,
                "selection_policy_registry_sha256": (
                    retrieval.selection_policy_registry_sha256
                ),
                "playbook_registry_sha256": (
                    self._capability_registry.playbook_registry_sha256
                ),
                "runtime_eligible_selections": eligible,
                "supported_change_domain": "CAPABILITY_RESELECTION_ONLY",
                "forbidden_change_domains": list(_FORBIDDEN_CHANGE_DOMAINS),
                "authority_constraints": replan_denied_authority(),
                "status": "READY_FOR_BOUNDED_AUTHORING",
                "next_stage": "BOUNDED_REPLAN_CANDIDATE_AUTHORING",
            }
            packet_id = "replan_authoring_" + hashlib.sha256(
                _canonical_json(base)
            ).hexdigest()[:20]
            packet = {
                "schema_version": base["schema_version"],
                "replan_authoring_readiness_id": packet_id,
                **{
                    key: value
                    for key, value in base.items()
                    if key != "schema_version"
                },
            }
            _validate_schema(
                packet,
                self._schema_root / "replan_authoring_readiness_packet.schema.json",
            )

            refreshed = ReplanRecommendationSnapshotBuilder(
                self._runs_root
            ).build(
                task_id=task_id,
                source_plan_id=source_plan.plan_id,
                trigger=ReplanTrigger(str(snapshot["trigger"])),
                reason=str(snapshot["reason"]),
                source_work_node_id=(
                    str(snapshot["source_work_node_id"])
                    if snapshot["source_work_node_id"] is not None
                    else None
                ),
            )
            if refreshed != current_snapshot:
                raise ReplanAuthoringReadinessError(
                    "Source plan or event head changed while preparing authoring"
                )
            return packet
        except ReplanAuthoringReadinessError:
            raise
        except (
            FocusedPlanCompilationStoreError,
            FocusedPlanError,
            KeyError,
            OpenAIReplanRecommendationError,
            ProviderCallStoreError,
            ResearchPlanStoreError,
            TaskDecompositionBundleStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanAuthoringReadinessError(
                "Cannot verify bounded replan authoring sources"
            ) from error


class ReplanAuthoringReadinessStore:
    """Persist one immutable readiness packet and recheck current sources."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        try:
            self._capability_registry = capability_registry or CapabilityRegistry()
            self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
                self._capability_registry
            )
        except ValueError as error:
            raise ReplanAuthoringReadinessError(
                "Cannot initialize replan readiness Store Registries"
            ) from error

    def persist(
        self,
        packet: Mapping[str, Any],
    ) -> ReplanAuthoringReadinessBundle:
        payload = dict(packet)
        self._validate_packet(payload)
        rebuilt = ReplanAuthoringReadinessPacketBuilder(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        ).build(
            task_id=str(payload["task_id"]),
            recommendation_call_id=str(payload["recommendation_call_id"]),
            source_focused_plan_compilation_id=str(
                payload["source_focused_plan_compilation_id"]
            ),
        )
        if rebuilt != payload:
            raise ReplanAuthoringReadinessError(
                "Readiness packet differs from current deterministic provenance"
            )
        task_id = str(payload["task_id"])
        readiness_id = str(payload["replan_authoring_readiness_id"])
        _validate_readiness_identity(task_id, readiness_id)
        packet_content = _canonical_json(payload) + b"\n"
        task_root = self._runs_root / task_id
        _assert_private_directory(task_root, within=self._runs_root)
        readiness_root = task_root / "replan_authoring" / "readiness"
        _ensure_private_directory(readiness_root, within=self._runs_root)
        target = readiness_root / readiness_id
        packet_artifact = _artifact_reference(
            "replan_authoring_readiness_packet",
            (target / _PACKET_FILENAME).relative_to(self._runs_root).as_posix(),
            packet_content,
        )
        index = {
            "schema_version": "1.0.0",
            "task_id": task_id,
            "replan_authoring_readiness_id": readiness_id,
            "persisted_at_utc": datetime.now(UTC).isoformat(),
            "source_recommendation_receipt_artifact": dict(
                payload["recommendation_receipt_artifact"]
            ),
            "source_plan_artifact": dict(payload["source_plan_artifact"]),
            "source_focused_plan_compilation_artifact": dict(
                payload["source_focused_plan_compilation_artifact"]
            ),
            "source_decomposition_bundle_artifact": dict(
                payload["source_decomposition_bundle_artifact"]
            ),
            "files": [packet_artifact],
        }
        _validate_schema(
            index,
            self._schema_root
            / "replan_authoring_readiness_artifact_index.schema.json",
        )
        index_content = _canonical_json(index) + b"\n"

        with _FileLock(readiness_root / ".readiness.lock"):
            if target.exists():
                existing = self.load(
                    task_id=task_id,
                    replan_authoring_readiness_id=readiness_id,
                )
                if existing.packet != payload:
                    raise ReplanAuthoringReadinessError(
                        "Replan readiness ID collision"
                    )
                return existing
            staging = Path(
                tempfile.mkdtemp(prefix=".readiness_staging_", dir=readiness_root)
            )
            os.chmod(staging, 0o700)
            try:
                _write_private(staging / _PACKET_FILENAME, packet_content)
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(readiness_root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load(
                        task_id=task_id,
                        replan_authoring_readiness_id=readiness_id,
                    )
                    if existing.packet != payload:
                        raise ReplanAuthoringReadinessError(
                            "Replan readiness ID collision"
                        ) from error
                    return existing
                raise ReplanAuthoringReadinessError(
                    "Cannot persist replan authoring readiness packet"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load(
            task_id=task_id,
            replan_authoring_readiness_id=readiness_id,
        )

    def load(
        self,
        *,
        task_id: str,
        replan_authoring_readiness_id: str,
    ) -> ReplanAuthoringReadinessBundle:
        """Load immutable historical content without granting current authority."""

        _validate_readiness_identity(task_id, replan_authoring_readiness_id)
        target = self._target(task_id, replan_authoring_readiness_id)
        _assert_private_directory(target, within=self._runs_root)
        try:
            names = {item.name for item in target.iterdir()}
        except OSError as error:
            raise ReplanAuthoringReadinessError(
                "Cannot enumerate replan authoring readiness bundle"
            ) from error
        if names != _EXPECTED_FILENAMES:
            raise ReplanAuthoringReadinessError(
                "Replan readiness bundle contains unindexed or missing files"
            )
        packet, packet_content = _read_private_json(target / _PACKET_FILENAME)
        index, index_content = _read_private_json(target / _INDEX_FILENAME)
        self._validate_packet(packet)
        _validate_schema(
            index,
            self._schema_root
            / "replan_authoring_readiness_artifact_index.schema.json",
        )
        if (
            packet_content != _canonical_json(packet) + b"\n"
            or index_content != _canonical_json(index) + b"\n"
        ):
            raise ReplanAuthoringReadinessError(
                "Replan readiness bundle is not canonical JSON"
            )
        if (
            packet["task_id"] != task_id
            or packet["replan_authoring_readiness_id"]
            != replan_authoring_readiness_id
            or index["task_id"] != task_id
            or index["replan_authoring_readiness_id"]
            != replan_authoring_readiness_id
        ):
            raise ReplanAuthoringReadinessError(
                "Replan readiness identity does not match its path"
            )
        expected_id = _readiness_id(packet)
        if expected_id != replan_authoring_readiness_id:
            raise ReplanAuthoringReadinessError(
                "Replan readiness content identity is invalid"
            )
        packet_artifact = _artifact_reference(
            "replan_authoring_readiness_packet",
            (target / _PACKET_FILENAME).relative_to(self._runs_root).as_posix(),
            packet_content,
        )
        if (
            index["files"] != [packet_artifact]
            or index["source_recommendation_receipt_artifact"]
            != packet["recommendation_receipt_artifact"]
            or index["source_plan_artifact"] != packet["source_plan_artifact"]
            or index["source_focused_plan_compilation_artifact"]
            != packet["source_focused_plan_compilation_artifact"]
            or index["source_decomposition_bundle_artifact"]
            != packet["source_decomposition_bundle_artifact"]
        ):
            raise ReplanAuthoringReadinessError(
                "Replan readiness Artifact Index failed integrity check"
            )
        index_artifact = _artifact_reference(
            "replan_authoring_readiness_artifact_index",
            (target / _INDEX_FILENAME).relative_to(self._runs_root).as_posix(),
            index_content,
        )
        return ReplanAuthoringReadinessBundle(
            task_id=task_id,
            replan_authoring_readiness_id=replan_authoring_readiness_id,
            packet=packet,
            artifact_index=index,
            packet_artifact=packet_artifact,
            artifact_index_artifact=index_artifact,
        )

    def verify_current(
        self,
        bundle: ReplanAuthoringReadinessBundle,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> ReplanAuthoringReadinessBundle:
        reloaded = self.load(
            task_id=bundle.task_id,
            replan_authoring_readiness_id=(
                bundle.replan_authoring_readiness_id
            ),
        )
        if reloaded != bundle:
            raise ReplanAuthoringReadinessError(
                "Current verification input differs from immutable readiness packet"
            )
        rebuilt = ReplanAuthoringReadinessPacketBuilder(
            self._runs_root,
            capability_registry=capability_registry or self._capability_registry,
            workflow_registry=(
                workflow_registry
                if workflow_registry is not None
                else (
                    self._workflow_registry
                    if capability_registry is None
                    else None
                )
            ),
        ).build(
            task_id=bundle.task_id,
            recommendation_call_id=str(
                reloaded.packet["recommendation_call_id"]
            ),
            source_focused_plan_compilation_id=str(
                reloaded.packet["source_focused_plan_compilation_id"]
            ),
        )
        if rebuilt != reloaded.packet:
            raise ReplanAuthoringReadinessError(
                "Replan authoring sources or current Registry changed"
            )
        return reloaded

    def _validate_packet(self, packet: Mapping[str, Any]) -> None:
        _validate_schema(
            packet,
            self._schema_root / "replan_authoring_readiness_packet.schema.json",
        )

    def _target(self, task_id: str, readiness_id: str) -> Path:
        target = (
            self._runs_root
            / task_id
            / "replan_authoring"
            / "readiness"
            / readiness_id
        ).absolute()
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise ReplanAuthoringReadinessError(
                "Replan readiness path escapes runs root"
            ) from error
        return target


def _readiness_id(packet: Mapping[str, Any]) -> str:
    payload = dict(packet)
    payload.pop("replan_authoring_readiness_id", None)
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()[:20]
    return f"replan_authoring_{digest}"


def _validate_identity(task_id: str, call_id: str, compilation_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
        raise ReplanAuthoringReadinessError("Invalid authoring task_id")
    if not _CALL_ID.fullmatch(call_id):
        raise ReplanAuthoringReadinessError("Invalid recommendation_call_id")
    if not _COMPILATION_ID.fullmatch(compilation_id):
        raise ReplanAuthoringReadinessError(
            "Invalid source_focused_plan_compilation_id"
        )


def _validate_readiness_identity(task_id: str, readiness_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
        raise ReplanAuthoringReadinessError("Invalid readiness task_id")
    if not _READINESS_ID.fullmatch(readiness_id):
        raise ReplanAuthoringReadinessError(
            "Invalid replan_authoring_readiness_id"
        )


def _validate_schema(payload: Mapping[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(dict(payload))
    except (
        OSError,
        json.JSONDecodeError,
        RecursionError,
        SchemaError,
        ValidationError,
    ) as error:
        raise ReplanAuthoringReadinessError(
            f"Replan authoring Artifact failed schema validation: {path.name}"
        ) from error


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _artifact_reference(
    artifact_type: str,
    relative_path: str,
    content: bytes,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def _assert_private_directory(path: Path, *, within: Path) -> None:
    try:
        relative = path.absolute().relative_to(within)
    except ValueError as error:
        raise ReplanAuthoringReadinessError(
            "Replan authoring path escapes runs root"
        ) from error
    current = within
    try:
        for component in relative.parts:
            current /= component
            metadata = current.lstat()
            if (
                stat.S_ISLNK(metadata.st_mode)
                or not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_mode & 0o077
            ):
                raise ReplanAuthoringReadinessError(
                    "Replan authoring directory is absent or unsafe"
                )
    except FileNotFoundError as error:
        raise ReplanAuthoringReadinessError(
            "Replan authoring directory is absent or unsafe"
        ) from error


def _ensure_private_directory(path: Path, *, within: Path) -> None:
    try:
        relative = path.absolute().relative_to(within)
    except ValueError as error:
        raise ReplanAuthoringReadinessError(
            "Replan authoring path escapes runs root"
        ) from error
    current = within
    for component in relative.parts:
        current /= component
        if current.exists():
            _assert_private_directory(current, within=within)
            continue
        try:
            current.mkdir(mode=0o700)
            _fsync_directory(current.parent)
        except FileExistsError:
            _assert_private_directory(current, within=within)


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content)


def _read_private_json(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise ReplanAuthoringReadinessError(
            "Cannot read replan readiness Artifact"
        ) from error
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_mode & 0o077
        ):
            raise ReplanAuthoringReadinessError(
                "Replan readiness Artifact is not one private regular file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = -1
            content = handle.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReplanAuthoringReadinessError(
            "Replan readiness Artifact is not valid UTF-8 JSON"
        ) from error
    if not isinstance(payload, dict):
        raise ReplanAuthoringReadinessError(
            "Replan readiness Artifact must contain a JSON object"
        )
    return payload, content


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class _FileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: BinaryIO | None = None

    def __enter__(self) -> Self:
        descriptor = os.open(
            self._path,
            os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_mode & 0o077
        ):
            os.close(descriptor)
            raise ReplanAuthoringReadinessError(
                "Replan readiness lock is unsafe"
            )
        self._handle = os.fdopen(descriptor, "r+b", closefd=True)
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *_: object) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
