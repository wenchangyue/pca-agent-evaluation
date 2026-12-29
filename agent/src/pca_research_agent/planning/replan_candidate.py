"""Compile and persist bounded Capability-reselection plan candidates."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.planning.builder import (
    CapabilitySelection,
    ResearchPlanBuilder,
    ResearchPlanError,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.planning.models import (
    PlanChangeSummary,
    ResearchPlanGraph,
    WorkNode,
    derive_plan_change_summary,
)
from pca_research_agent.planning.replan_authoring import (
    ReplanAuthoringReadinessError,
    ReplanAuthoringReadinessStore,
    _artifact_reference,
    _assert_private_directory,
    _canonical_json,
    _ensure_private_directory,
    _FileLock,
    _fsync_directory,
    _read_private_json,
    _validate_schema,
    _write_private,
)
from pca_research_agent.planning.replan_recommendation import (
    replan_denied_authority,
)
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from pca_research_agent.resources import resource_root

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_READINESS_ID = re.compile(r"^replan_authoring_[0-9a-f]{20}$")
_CANDIDATE_ID = re.compile(r"^replan_candidate_[0-9a-f]{20}$")
_CANDIDATE_FILENAME = "replan_candidate.json"
_INDEX_FILENAME = "artifact_index.json"
_EXPECTED_FILENAMES = {_CANDIDATE_FILENAME, _INDEX_FILENAME}
_LEGACY_NEXT_STAGE = "REPLAN_INDEPENDENT_REVIEW_NOT_IMPLEMENTED"
_NEXT_STAGE = "REPLAN_INDEPENDENT_REVIEW"


class ReplanCandidateError(RuntimeError):
    """Raised when a bounded candidate cannot be trusted or persisted."""


@dataclass(frozen=True, slots=True)
class ReplanCapabilitySelection:
    node_id: str
    capability_class: str
    capability_id: str
    version: str
    selection_reason: str


@dataclass(frozen=True, slots=True)
class ReplanSelectionDecision:
    node_id: str
    capability_class: str
    source_capability_id: str
    source_version: str
    selected_capability_id: str
    selected_version: str
    selected_maturity: str
    selected_requires_approval: bool
    selection_reason: str
    changed: bool


@dataclass(frozen=True, slots=True)
class ReplanCandidate:
    schema_version: str
    replan_candidate_id: str
    task_id: str
    authored_by: str
    authoring_source: str
    proposal_reason: str
    replan_authoring_readiness_id: str
    readiness_packet_artifact: dict[str, Any]
    readiness_artifact_index_artifact: dict[str, Any]
    recommendation_call_id: str
    recommendation_receipt_artifact: dict[str, Any]
    replan_snapshot_id: str
    source_plan_id: str
    source_plan_version: int
    source_plan_sha256: str
    source_plan_artifact: dict[str, Any]
    source_last_event_id: str | None
    source_work_node_id: str | None
    trigger: str
    reason: str
    source_focused_plan_compilation_id: str
    source_focused_plan_compilation_artifact: dict[str, Any]
    source_decomposition_bundle_id: str
    source_decomposition_bundle_artifact: dict[str, Any]
    source_decomposition_graph_id: str
    source_decomposition_review_id: str
    source_decomposition_retrieval_id: str
    source_plan_graph_id: str
    source_plan_review_id: str
    source_plan_retrieval_id: str
    registry_version: str
    selection_policy_registry_sha256: str
    playbook_registry_sha256: str
    supported_change_domain: str
    selection_decisions: tuple[ReplanSelectionDecision, ...]
    fresh_candidate_plan: ResearchPlanGraph
    fresh_candidate_plan_sha256: str
    change_summary: PlanChangeSummary
    requested_experimental_approvals: tuple[str, ...]
    authority_constraints: dict[str, bool]
    status: str
    next_stage: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["selection_decisions"] = [
            asdict(item) for item in self.selection_decisions
        ]
        payload["fresh_candidate_plan"] = self.fresh_candidate_plan.to_dict()
        payload["change_summary"] = _json_value(asdict(self.change_summary))
        payload["requested_experimental_approvals"] = list(
            self.requested_experimental_approvals
        )
        return _json_value(payload)


@dataclass(frozen=True, slots=True)
class ReplanCandidateBundle:
    task_id: str
    replan_candidate_id: str
    candidate: ReplanCandidate
    artifact_index: dict[str, Any]
    candidate_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class ReplanCandidateCompiler:
    """Rebuild a fresh plan from one exact, complete reselection proposal."""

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
            raise ReplanCandidateError(
                "Cannot initialize bounded replan candidate Registries"
            ) from error

    def compile(
        self,
        *,
        task_id: str,
        replan_authoring_readiness_id: str,
        selections: Sequence[ReplanCapabilitySelection],
        authored_by: str,
        proposal_reason: str,
        authoring_source: str = "CODEX_HOST",
    ) -> ReplanCandidate:
        _validate_identity(task_id, replan_authoring_readiness_id)
        normalized_author = _required_text(authored_by, "authored_by")
        normalized_reason = _required_text(proposal_reason, "proposal_reason")
        if authoring_source != "CODEX_HOST":
            raise ReplanCandidateError(
                "v0 bounded candidate authoring only accepts CODEX_HOST provenance"
            )
        try:
            readiness_store = ReplanAuthoringReadinessStore(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            readiness = readiness_store.verify_current(
                readiness_store.load(
                    task_id=task_id,
                    replan_authoring_readiness_id=(
                        replan_authoring_readiness_id
                    ),
                )
            )
            packet = readiness.packet
            if packet["supported_change_domain"] != "CAPABILITY_RESELECTION_ONLY":
                raise ReplanCandidateError(
                    "Readiness packet does not permit Capability reselection"
                )

            focused_store = FocusedPlanCompilationStore(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            focused = focused_store.verify_current(
                focused_store.load(
                    task_id=task_id,
                    focused_plan_compilation_id=str(
                        packet["source_focused_plan_compilation_id"]
                    ),
                )
            )
            source_plan = focused.result.plan
            if (
                source_plan.plan_id != packet["source_plan_id"]
                or source_plan.plan_version != packet["source_plan_version"]
                or focused.artifact_index_artifact
                != packet["source_focused_plan_compilation_artifact"]
            ):
                raise ReplanCandidateError(
                    "Readiness packet differs from the exact focused source"
                )

            source_by_key = _source_nodes_by_key(source_plan.nodes)
            selection_by_key = _normalize_selections(selections)
            if set(selection_by_key) != set(source_by_key):
                raise ReplanCandidateError(
                    "Reselection must contain exactly one choice for every source "
                    "node and Capability class"
                )
            eligible = {
                (
                    str(item["node_id"]),
                    str(item["capability_class"]),
                    str(item["capability_id"]),
                    str(item["version"]),
                ): dict(item)
                for item in packet["runtime_eligible_selections"]
            }
            decisions: list[ReplanSelectionDecision] = []
            builder_selections: list[CapabilitySelection] = []
            retained_approvals: list[str] = []
            requested_approvals: list[str] = []
            changed_count = 0
            for key in sorted(source_by_key):
                source = source_by_key[key]
                selected = selection_by_key[key]
                eligible_item = eligible.get(
                    (
                        selected.node_id,
                        selected.capability_class,
                        selected.capability_id,
                        selected.version,
                    )
                )
                if eligible_item is None:
                    raise ReplanCandidateError(
                        "Reselection references a Capability outside the exact "
                        "readiness allow-list"
                    )
                changed = (
                    source.capability_id != selected.capability_id
                    or source.capability_version != selected.version
                )
                changed_count += int(changed)
                requires_approval = bool(eligible_item["requires_approval"])
                approval_key = f"{selected.capability_id}@{selected.version}"
                if requires_approval:
                    if (
                        not changed
                        and source.approval_status == "APPROVED"
                    ):
                        retained_approvals.append(approval_key)
                    else:
                        requested_approvals.append(approval_key)
                decisions.append(
                    ReplanSelectionDecision(
                        node_id=selected.node_id,
                        capability_class=selected.capability_class,
                        source_capability_id=source.capability_id,
                        source_version=source.capability_version,
                        selected_capability_id=selected.capability_id,
                        selected_version=selected.version,
                        selected_maturity=str(eligible_item["maturity"]),
                        selected_requires_approval=requires_approval,
                        selection_reason=selected.selection_reason,
                        changed=changed,
                    )
                )
                builder_selections.append(
                    CapabilitySelection(
                        node_id=selected.node_id,
                        capability_id=selected.capability_id,
                        version=selected.version,
                    )
                )
            if changed_count == 0:
                raise ReplanCandidateError(
                    "Capability reselection must change at least one exact version"
                )

            candidate_plan = ResearchPlanBuilder(
                self._capability_registry
            ).build(
                task_id=task_id,
                graph=focused.result.candidate.focused_graph,
                review=focused.result.review_receipt.scientific_review,
                selections=tuple(builder_selections),
                experimental_approvals=tuple(sorted(set(retained_approvals))),
            )
            _validate_candidate_scope(
                source_plan=source_plan,
                candidate_plan=candidate_plan,
                source_by_key=source_by_key,
            )
            candidate_by_key = _source_nodes_by_key(candidate_plan.nodes)
            verified_change_count, verified_requests = (
                _validate_selection_decisions(
                    source_by_key=source_by_key,
                    candidate_by_key=candidate_by_key,
                    decisions=tuple(decisions),
                )
            )
            if (
                verified_change_count != changed_count
                or verified_requests != tuple(sorted(set(requested_approvals)))
            ):
                raise ReplanCandidateError(
                    "Candidate experimental-approval boundary is inconsistent"
                )
            change_summary = derive_plan_change_summary(
                source_plan.nodes,
                candidate_plan.nodes,
            )
            if not (
                change_summary.added_work_node_ids
                or change_summary.removed_work_node_ids
                or change_summary.modified_work_node_ids
            ):
                raise ReplanCandidateError(
                    "Deterministic candidate does not differ from the source plan"
                )

            plan_sha256 = hashlib.sha256(
                _canonical_json(candidate_plan.to_dict()) + b"\n"
            ).hexdigest()
            base = {
                "schema_version": "1.1.0",
                "task_id": task_id,
                "authored_by": normalized_author,
                "authoring_source": authoring_source,
                "proposal_reason": normalized_reason,
                "replan_authoring_readiness_id": (
                    replan_authoring_readiness_id
                ),
                "readiness_packet_artifact": dict(readiness.packet_artifact),
                "readiness_artifact_index_artifact": dict(
                    readiness.artifact_index_artifact
                ),
                "recommendation_call_id": packet["recommendation_call_id"],
                "recommendation_receipt_artifact": dict(
                    packet["recommendation_receipt_artifact"]
                ),
                "replan_snapshot_id": packet["replan_snapshot_id"],
                "source_plan_id": packet["source_plan_id"],
                "source_plan_version": packet["source_plan_version"],
                "source_plan_sha256": packet["source_plan_sha256"],
                "source_plan_artifact": dict(packet["source_plan_artifact"]),
                "source_last_event_id": packet["source_last_event_id"],
                "source_work_node_id": packet["source_work_node_id"],
                "trigger": packet["trigger"],
                "reason": packet["reason"],
                "source_focused_plan_compilation_id": packet[
                    "source_focused_plan_compilation_id"
                ],
                "source_focused_plan_compilation_artifact": dict(
                    packet["source_focused_plan_compilation_artifact"]
                ),
                "source_decomposition_bundle_id": packet[
                    "source_decomposition_bundle_id"
                ],
                "source_decomposition_bundle_artifact": dict(
                    packet["source_decomposition_bundle_artifact"]
                ),
                "source_decomposition_graph_id": packet["source_graph_id"],
                "source_decomposition_review_id": packet["source_review_id"],
                "source_decomposition_retrieval_id": packet[
                    "source_retrieval_id"
                ],
                "source_plan_graph_id": source_plan.graph_id,
                "source_plan_review_id": source_plan.review_id,
                "source_plan_retrieval_id": source_plan.retrieval_id,
                "registry_version": candidate_plan.registry_version,
                "selection_policy_registry_sha256": packet[
                    "selection_policy_registry_sha256"
                ],
                "playbook_registry_sha256": packet[
                    "playbook_registry_sha256"
                ],
                "supported_change_domain": "CAPABILITY_RESELECTION_ONLY",
                "selection_decisions": [asdict(item) for item in decisions],
                "fresh_candidate_plan": candidate_plan.to_dict(),
                "fresh_candidate_plan_sha256": plan_sha256,
                "change_summary": _json_value(asdict(change_summary)),
                "requested_experimental_approvals": sorted(
                    set(requested_approvals)
                ),
                "authority_constraints": replan_denied_authority(),
                "status": "INDEPENDENT_REPLAN_REVIEW_REQUIRED",
                "next_stage": _NEXT_STAGE,
            }
            candidate_id = "replan_candidate_" + hashlib.sha256(
                _canonical_json(base)
            ).hexdigest()[:20]
            payload = {
                "schema_version": base["schema_version"],
                "replan_candidate_id": candidate_id,
                **{
                    key: value
                    for key, value in base.items()
                    if key != "schema_version"
                },
            }
            self._validate_payload(payload)

            refreshed = readiness_store.verify_current(readiness)
            if refreshed != readiness:
                raise ReplanCandidateError(
                    "Authoring sources changed while compiling the candidate"
                )
            return _candidate_from_payload(payload)
        except ReplanCandidateError:
            raise
        except (
            FocusedPlanCompilationStoreError,
            KeyError,
            ReplanAuthoringReadinessError,
            ResearchPlanError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanCandidateError(
                "Cannot compile bounded replan candidate from exact sources"
            ) from error

    def verify(self, candidate: ReplanCandidate) -> ReplanCandidate:
        """Rebuild one candidate from current sources before it gains any use."""

        rebuilt = self.compile(
            task_id=candidate.task_id,
            replan_authoring_readiness_id=(
                candidate.replan_authoring_readiness_id
            ),
            selections=tuple(
                ReplanCapabilitySelection(
                    node_id=item.node_id,
                    capability_class=item.capability_class,
                    capability_id=item.selected_capability_id,
                    version=item.selected_version,
                    selection_reason=item.selection_reason,
                )
                for item in candidate.selection_decisions
            ),
            authored_by=candidate.authored_by,
            proposal_reason=candidate.proposal_reason,
            authoring_source=candidate.authoring_source,
        )
        if candidate.schema_version == "1.0.0":
            rebuilt = replace(
                rebuilt,
                schema_version="1.0.0",
                replan_candidate_id="",
                next_stage=_LEGACY_NEXT_STAGE,
            )
            rebuilt = replace(
                rebuilt,
                replan_candidate_id=_candidate_id(rebuilt.to_dict()),
            )
        if rebuilt != candidate:
            raise ReplanCandidateError(
                "Candidate differs from current deterministic compilation"
            )
        return candidate

    def _validate_payload(self, payload: Mapping[str, Any]) -> None:
        _validate_schema(
            payload,
            self._schema_root / "replan_candidate.schema.json",
        )
        plan = payload.get("fresh_candidate_plan")
        if not isinstance(plan, Mapping):
            raise ReplanCandidateError("fresh_candidate_plan must be an object")
        _validate_schema(
            plan,
            self._schema_root / "research_plan_graph.schema.json",
        )


class ReplanCandidateStore:
    """Persist one immutable candidate without creating a plan successor."""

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
            raise ReplanCandidateError(
                "Cannot initialize bounded replan candidate Store Registries"
            ) from error
        self._compiler = ReplanCandidateCompiler(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )

    def persist(self, candidate: ReplanCandidate) -> ReplanCandidateBundle:
        try:
            return self._persist(candidate)
        except ReplanCandidateError:
            raise
        except (
            FocusedPlanCompilationStoreError,
            ReplanAuthoringReadinessError,
        ) as error:
            raise ReplanCandidateError(
                f"Replan candidate storage integrity check failed: {error}"
            ) from error

    def _persist(self, candidate: ReplanCandidate) -> ReplanCandidateBundle:
        self._compiler.verify(candidate)
        task_id = candidate.task_id
        candidate_id = candidate.replan_candidate_id
        _validate_candidate_identity(task_id, candidate_id)
        content = _canonical_json(candidate.to_dict()) + b"\n"
        task_root = self._runs_root / task_id
        _assert_private_directory(task_root, within=self._runs_root)
        candidates_root = task_root / "replan_authoring" / "candidates"
        _ensure_private_directory(candidates_root, within=self._runs_root)
        target = candidates_root / candidate_id
        candidate_artifact = _artifact_reference(
            "replan_candidate",
            (target / _CANDIDATE_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content,
        )
        index = _candidate_index(
            candidate=candidate,
            persisted_at_utc=datetime.now(UTC).isoformat(),
            candidate_artifact=candidate_artifact,
        )
        _validate_schema(
            index,
            self._schema_root / "replan_candidate_artifact_index.schema.json",
        )
        _validate_persisted_at(index.get("persisted_at_utc"))
        index_content = _canonical_json(index) + b"\n"

        with _FileLock(candidates_root / ".candidates.lock"):
            if target.exists():
                existing = self.load(
                    task_id=task_id,
                    replan_candidate_id=candidate_id,
                )
                if existing.candidate != candidate:
                    raise ReplanCandidateError("Replan candidate ID collision")
                return existing
            staging = Path(
                tempfile.mkdtemp(
                    prefix=".candidate_staging_",
                    dir=candidates_root,
                )
            )
            os.chmod(staging, 0o700)
            try:
                _write_private(staging / _CANDIDATE_FILENAME, content)
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                staged_payload, staged_content = _read_private_json(
                    staging / _CANDIDATE_FILENAME
                )
                staged_index, staged_index_content = _read_private_json(
                    staging / _INDEX_FILENAME
                )
                if (
                    staged_payload != candidate.to_dict()
                    or staged_content != content
                    or staged_index != index
                    or staged_index_content != index_content
                ):
                    raise ReplanCandidateError(
                        "Staged replan candidate differs before publication"
                    )
                self._compiler.verify(candidate)
                self._verify_historical(candidate)
                os.rename(staging, target)
                _fsync_directory(candidates_root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load(
                        task_id=task_id,
                        replan_candidate_id=candidate_id,
                    )
                    if existing.candidate != candidate:
                        raise ReplanCandidateError(
                            "Replan candidate ID collision"
                        ) from error
                    return existing
                raise ReplanCandidateError(
                    "Cannot persist bounded replan candidate"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load(task_id=task_id, replan_candidate_id=candidate_id)

    def load(
        self,
        *,
        task_id: str,
        replan_candidate_id: str,
    ) -> ReplanCandidateBundle:
        """Load immutable historical content without granting current authority."""

        try:
            return self._load(
                task_id=task_id,
                replan_candidate_id=replan_candidate_id,
            )
        except ReplanCandidateError:
            raise
        except (
            FocusedPlanCompilationStoreError,
            ReplanAuthoringReadinessError,
        ) as error:
            raise ReplanCandidateError(
                f"Replan candidate storage integrity check failed: {error}"
            ) from error

    def _load(
        self,
        *,
        task_id: str,
        replan_candidate_id: str,
    ) -> ReplanCandidateBundle:

        _validate_candidate_identity(task_id, replan_candidate_id)
        target = self._target(task_id, replan_candidate_id)
        _assert_private_directory(target, within=self._runs_root)
        try:
            names = {item.name for item in target.iterdir()}
        except OSError as error:
            raise ReplanCandidateError(
                "Cannot enumerate bounded replan candidate bundle"
            ) from error
        if names != _EXPECTED_FILENAMES:
            raise ReplanCandidateError(
                "Replan candidate bundle contains unindexed or missing files"
            )
        payload, content = _read_private_json(target / _CANDIDATE_FILENAME)
        index, index_content = _read_private_json(target / _INDEX_FILENAME)
        self._compiler._validate_payload(payload)
        _validate_schema(
            index,
            self._schema_root / "replan_candidate_artifact_index.schema.json",
        )
        if (
            content != _canonical_json(payload) + b"\n"
            or index_content != _canonical_json(index) + b"\n"
        ):
            raise ReplanCandidateError(
                "Replan candidate bundle is not canonical JSON"
            )
        candidate = _candidate_from_payload(payload)
        if (
            candidate.task_id != task_id
            or candidate.replan_candidate_id != replan_candidate_id
            or _candidate_id(payload) != replan_candidate_id
            or index["task_id"] != task_id
            or index["replan_candidate_id"] != replan_candidate_id
        ):
            raise ReplanCandidateError(
                "Replan candidate identity does not match its path"
            )
        self._verify_historical(candidate)
        candidate_artifact = _artifact_reference(
            "replan_candidate",
            (target / _CANDIDATE_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content,
        )
        expected_index = _candidate_index(
            candidate=candidate,
            persisted_at_utc=str(index["persisted_at_utc"]),
            candidate_artifact=candidate_artifact,
        )
        if index != expected_index:
            raise ReplanCandidateError(
                "Replan candidate Artifact Index failed integrity check"
            )
        index_artifact = _artifact_reference(
            "replan_candidate_artifact_index",
            (target / _INDEX_FILENAME).relative_to(self._runs_root).as_posix(),
            index_content,
        )
        return ReplanCandidateBundle(
            task_id=task_id,
            replan_candidate_id=replan_candidate_id,
            candidate=candidate,
            artifact_index=index,
            candidate_artifact=candidate_artifact,
            artifact_index_artifact=index_artifact,
        )

    def _verify_historical(self, candidate: ReplanCandidate) -> None:
        """Deep-check frozen sources without claiming they remain current."""

        try:
            readiness = ReplanAuthoringReadinessStore(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).load(
                task_id=candidate.task_id,
                replan_authoring_readiness_id=(
                    candidate.replan_authoring_readiness_id
                ),
            )
            packet = readiness.packet
            if (
                readiness.packet_artifact != candidate.readiness_packet_artifact
                or readiness.artifact_index_artifact
                != candidate.readiness_artifact_index_artifact
                or packet["recommendation_call_id"]
                != candidate.recommendation_call_id
                or packet["recommendation_receipt_artifact"]
                != candidate.recommendation_receipt_artifact
                or packet["replan_snapshot_id"] != candidate.replan_snapshot_id
                or packet["source_plan_id"] != candidate.source_plan_id
                or packet["source_last_event_id"]
                != candidate.source_last_event_id
                or packet["source_work_node_id"]
                != candidate.source_work_node_id
                or packet["trigger"] != candidate.trigger
                or packet["reason"] != candidate.reason
                or packet["source_focused_plan_compilation_id"]
                != candidate.source_focused_plan_compilation_id
                or packet["source_focused_plan_compilation_artifact"]
                != candidate.source_focused_plan_compilation_artifact
                or packet["source_decomposition_bundle_id"]
                != candidate.source_decomposition_bundle_id
                or packet["source_decomposition_bundle_artifact"]
                != candidate.source_decomposition_bundle_artifact
                or packet["source_graph_id"]
                != candidate.source_decomposition_graph_id
                or packet["source_review_id"]
                != candidate.source_decomposition_review_id
                or packet["source_retrieval_id"]
                != candidate.source_decomposition_retrieval_id
                or packet["registry_version"] != candidate.registry_version
                or packet["selection_policy_registry_sha256"]
                != candidate.selection_policy_registry_sha256
                or packet["playbook_registry_sha256"]
                != candidate.playbook_registry_sha256
            ):
                raise ReplanCandidateError(
                    "Candidate differs from its frozen readiness provenance"
                )

            focused = FocusedPlanCompilationStore(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).load(
                task_id=candidate.task_id,
                focused_plan_compilation_id=(
                    candidate.source_focused_plan_compilation_id
                ),
            )
            if (
                focused.artifact_index_artifact
                != candidate.source_focused_plan_compilation_artifact
            ):
                raise ReplanCandidateError(
                    "Candidate focused-plan source Artifact is invalid"
                )

            source_plan = ResearchPlanStore(self._runs_root).load(
                task_id=candidate.task_id,
                plan_id=candidate.source_plan_id,
            )
            source_content = _canonical_json(source_plan.to_dict()) + b"\n"
            source_path = (
                self._runs_root
                / candidate.task_id
                / "plans"
                / candidate.source_plan_id
                / "research_plan_graph.json"
            )
            source_artifact = _artifact_reference(
                "research_plan_graph",
                source_path.relative_to(self._runs_root).as_posix(),
                source_content,
            )
            if (
                source_plan.plan_version != candidate.source_plan_version
                or hashlib.sha256(source_content).hexdigest()
                != candidate.source_plan_sha256
                or source_artifact != candidate.source_plan_artifact
                or source_plan.graph_id != candidate.source_plan_graph_id
                or source_plan.review_id != candidate.source_plan_review_id
                or source_plan.retrieval_id != candidate.source_plan_retrieval_id
                or focused.result.plan != source_plan
                or focused.result.manifest.plan_id != source_plan.plan_id
            ):
                raise ReplanCandidateError(
                    "Candidate source ResearchPlanGraph provenance is invalid"
                )

            candidate_content = (
                _canonical_json(candidate.fresh_candidate_plan.to_dict()) + b"\n"
            )
            if (
                hashlib.sha256(candidate_content).hexdigest()
                != candidate.fresh_candidate_plan_sha256
                or candidate.fresh_candidate_plan.registry_version
                != candidate.registry_version
            ):
                raise ReplanCandidateError(
                    "Candidate plan content hash is invalid"
                )
            source_by_key = _source_nodes_by_key(source_plan.nodes)
            candidate_by_key = _source_nodes_by_key(
                candidate.fresh_candidate_plan.nodes
            )
            _validate_candidate_scope(
                source_plan=source_plan,
                candidate_plan=candidate.fresh_candidate_plan,
                source_by_key=source_by_key,
            )
            changed_count, expected_requested = _validate_selection_decisions(
                source_by_key=source_by_key,
                candidate_by_key=candidate_by_key,
                decisions=candidate.selection_decisions,
            )
            if (
                changed_count == 0
                or expected_requested
                != candidate.requested_experimental_approvals
            ):
                raise ReplanCandidateError(
                    "Candidate change or experimental-approval request is invalid"
                )
            if derive_plan_change_summary(
                source_plan.nodes,
                candidate.fresh_candidate_plan.nodes,
            ) != candidate.change_summary:
                raise ReplanCandidateError(
                    "Candidate source-to-plan change summary is invalid"
                )
        except ReplanCandidateError:
            raise
        except (
            KeyError,
            FocusedPlanCompilationStoreError,
            ReplanAuthoringReadinessError,
            ResearchPlanStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanCandidateError(
                "Cannot verify frozen bounded replan candidate provenance"
            ) from error

    def verify_current(
        self,
        bundle: ReplanCandidateBundle,
    ) -> ReplanCandidateBundle:
        reloaded = self.load(
            task_id=bundle.task_id,
            replan_candidate_id=bundle.replan_candidate_id,
        )
        if reloaded != bundle:
            raise ReplanCandidateError(
                "Current verification input differs from immutable replan candidate"
            )
        self._compiler.verify(reloaded.candidate)
        return reloaded

    def _target(self, task_id: str, candidate_id: str) -> Path:
        target = (
            self._runs_root
            / task_id
            / "replan_authoring"
            / "candidates"
            / candidate_id
        ).absolute()
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise ReplanCandidateError(
                "Replan candidate path escapes runs root"
            ) from error
        return target


def replan_selections_from_payload(
    values: Sequence[Mapping[str, Any]],
) -> tuple[ReplanCapabilitySelection, ...]:
    """Parse the exact public bounded-selection contract."""

    required = {
        "node_id",
        "capability_class",
        "capability_id",
        "version",
        "selection_reason",
    }
    parsed: list[ReplanCapabilitySelection] = []
    for value in values:
        if not isinstance(value, Mapping):
            raise ReplanCandidateError(
                "Each Replan Capability selection must be an object"
            )
        if set(value) != required:
            raise ReplanCandidateError(
                "Replan selection fields do not match the bounded contract"
            )
        parsed.append(
            ReplanCapabilitySelection(
                node_id=_required_text(value["node_id"], "node_id"),
                capability_class=_required_text(
                    value["capability_class"], "capability_class"
                ),
                capability_id=_required_text(
                    value["capability_id"], "capability_id"
                ),
                version=_required_text(value["version"], "version"),
                selection_reason=_required_text(
                    value["selection_reason"], "selection_reason"
                ),
            )
        )
    return tuple(parsed)


def _normalize_selections(
    selections: Sequence[ReplanCapabilitySelection],
) -> dict[tuple[str, str], ReplanCapabilitySelection]:
    if not selections:
        raise ReplanCandidateError("At least one exact reselection is required")
    result: dict[tuple[str, str], ReplanCapabilitySelection] = {}
    for item in selections:
        normalized = ReplanCapabilitySelection(
            node_id=_required_text(item.node_id, "node_id"),
            capability_class=_required_text(
                item.capability_class, "capability_class"
            ),
            capability_id=_required_text(item.capability_id, "capability_id"),
            version=_required_text(item.version, "version"),
            selection_reason=_required_text(
                item.selection_reason, "selection_reason"
            ),
        )
        key = (normalized.node_id, normalized.capability_class)
        if key in result:
            raise ReplanCandidateError(
                "Reselection contains duplicate node/Capability-class choices"
            )
        result[key] = normalized
    return result


def _source_nodes_by_key(
    nodes: Sequence[WorkNode],
) -> dict[tuple[str, str], WorkNode]:
    result: dict[tuple[str, str], WorkNode] = {}
    for node in nodes:
        key = (node.question_node_id, node.capability_class)
        if key in result:
            raise ReplanCandidateError(
                "v0 source plan has multiple implementations for one node/class"
            )
        result[key] = node
    if not result:
        raise ReplanCandidateError("v0 source plan has no WorkNode")
    return result


def _validate_candidate_scope(
    *,
    source_plan: ResearchPlanGraph,
    candidate_plan: ResearchPlanGraph,
    source_by_key: Mapping[tuple[str, str], WorkNode],
) -> None:
    candidate_by_key = _source_nodes_by_key(candidate_plan.nodes)
    if set(candidate_by_key) != set(source_by_key):
        raise ReplanCandidateError(
            "Candidate changed the source question or Capability-class scope"
        )
    if (
        candidate_plan.schema_version != "1.0.0"
        or candidate_plan.plan_version != 1
        or candidate_plan.task_id != source_plan.task_id
        or candidate_plan.graph_id != source_plan.graph_id
        or candidate_plan.review_id != source_plan.review_id
        or candidate_plan.retrieval_id != source_plan.retrieval_id
        or candidate_plan.registry_version != source_plan.registry_version
        or candidate_plan.coverage_budget != source_plan.coverage_budget
        or candidate_plan.global_stop_conditions
        != source_plan.global_stop_conditions
    ):
        raise ReplanCandidateError(
            "Candidate changed a forbidden source-plan field"
        )
    if any(
        value is not None
        for value in (
            candidate_plan.plan_series_id,
            candidate_plan.parent_plan_id,
            candidate_plan.parent_plan_version,
            candidate_plan.replan_trigger,
            candidate_plan.replan_reason,
            candidate_plan.replanned_by,
            candidate_plan.source_work_node_id,
            candidate_plan.source_last_event_id,
            candidate_plan.change_summary,
            candidate_plan.delivery_scope_contract_id,
            candidate_plan.delivery_scope_version,
            candidate_plan.delivery_scope_contract_artifact,
            candidate_plan.delivery_scope_approval_id,
            candidate_plan.delivery_scope_approval_artifact,
            candidate_plan.replan_authorization,
        )
    ) or candidate_plan.inherited_completion_records:
        raise ReplanCandidateError(
            "Candidate plan cannot claim successor or delivery-scope lineage"
        )
    source_dependencies = _dependency_keys(source_by_key)
    candidate_dependencies = _dependency_keys(candidate_by_key)
    if source_dependencies != candidate_dependencies:
        raise ReplanCandidateError(
            "Candidate changed the source question dependency topology"
        )
    for key in source_by_key:
        if source_by_key[key].question != candidate_by_key[key].question:
            raise ReplanCandidateError("Candidate changed a source question")


def _dependency_keys(
    by_key: Mapping[tuple[str, str], WorkNode],
) -> dict[tuple[str, str], tuple[tuple[str, str], ...]]:
    key_by_work = {node.work_node_id: key for key, node in by_key.items()}
    try:
        return {
            key: tuple(sorted(key_by_work[item] for item in node.dependencies))
            for key, node in by_key.items()
        }
    except KeyError as error:
        raise ReplanCandidateError(
            "Plan dependency references a WorkNode outside the bounded scope"
        ) from error


def _validate_selection_decisions(
    *,
    source_by_key: Mapping[tuple[str, str], WorkNode],
    candidate_by_key: Mapping[tuple[str, str], WorkNode],
    decisions: Sequence[ReplanSelectionDecision],
) -> tuple[int, tuple[str, ...]]:
    decision_by_key = {
        (item.node_id, item.capability_class): item for item in decisions
    }
    if len(decision_by_key) != len(decisions) or set(decision_by_key) != set(
        source_by_key
    ):
        raise ReplanCandidateError(
            "Candidate selection decisions do not cover exact source scope"
        )
    if set(candidate_by_key) != set(source_by_key):
        raise ReplanCandidateError(
            "Candidate Capability selections do not cover exact source scope"
        )

    requested: list[str] = []
    changed_count = 0
    for key, decision in decision_by_key.items():
        source = source_by_key[key]
        selected = candidate_by_key[key]
        changed = (
            source.capability_id != selected.capability_id
            or source.capability_version != selected.capability_version
        )
        if (
            decision.source_capability_id != source.capability_id
            or decision.source_version != source.capability_version
            or decision.selected_capability_id != selected.capability_id
            or decision.selected_version != selected.capability_version
            or decision.selected_maturity != selected.maturity
            or decision.selected_requires_approval
            is not (selected.maturity == "EXPERIMENTAL")
            or decision.changed is not changed
        ):
            raise ReplanCandidateError(
                "Candidate selection decision differs from source or plan"
            )
        changed_count += int(changed)
        if decision.selected_requires_approval:
            if changed and selected.approval_status == "APPROVED":
                raise ReplanCandidateError(
                    "Changed experimental Capability was auto-approved"
                )
            if not changed and selected.approval_status != source.approval_status:
                raise ReplanCandidateError(
                    "Candidate changed an unchanged experimental approval"
                )
            if selected.approval_status != "APPROVED":
                requested.append(
                    f"{selected.capability_id}@{selected.capability_version}"
                )
        elif selected.approval_status != "APPROVED":
            raise ReplanCandidateError(
                "Non-experimental Capability is unexpectedly blocked"
            )
    return changed_count, tuple(sorted(set(requested)))


def _candidate_from_payload(payload: Mapping[str, Any]) -> ReplanCandidate:
    decisions = payload.get("selection_decisions")
    plan = payload.get("fresh_candidate_plan")
    summary = payload.get("change_summary")
    authority = payload.get("authority_constraints")
    if (
        not isinstance(decisions, list)
        or any(not isinstance(item, Mapping) for item in decisions)
        or not isinstance(plan, Mapping)
        or not isinstance(summary, Mapping)
        or not isinstance(authority, Mapping)
    ):
        raise ReplanCandidateError("Replan candidate nested fields are invalid")
    return ReplanCandidate(
        schema_version=str(payload["schema_version"]),
        replan_candidate_id=str(payload["replan_candidate_id"]),
        task_id=str(payload["task_id"]),
        authored_by=str(payload["authored_by"]),
        authoring_source=str(payload["authoring_source"]),
        proposal_reason=str(payload["proposal_reason"]),
        replan_authoring_readiness_id=str(
            payload["replan_authoring_readiness_id"]
        ),
        readiness_packet_artifact=dict(payload["readiness_packet_artifact"]),
        readiness_artifact_index_artifact=dict(
            payload["readiness_artifact_index_artifact"]
        ),
        recommendation_call_id=str(payload["recommendation_call_id"]),
        recommendation_receipt_artifact=dict(
            payload["recommendation_receipt_artifact"]
        ),
        replan_snapshot_id=str(payload["replan_snapshot_id"]),
        source_plan_id=str(payload["source_plan_id"]),
        source_plan_version=int(payload["source_plan_version"]),
        source_plan_sha256=str(payload["source_plan_sha256"]),
        source_plan_artifact=dict(payload["source_plan_artifact"]),
        source_last_event_id=(
            str(payload["source_last_event_id"])
            if payload["source_last_event_id"] is not None
            else None
        ),
        source_work_node_id=(
            str(payload["source_work_node_id"])
            if payload["source_work_node_id"] is not None
            else None
        ),
        trigger=str(payload["trigger"]),
        reason=str(payload["reason"]),
        source_focused_plan_compilation_id=str(
            payload["source_focused_plan_compilation_id"]
        ),
        source_focused_plan_compilation_artifact=dict(
            payload["source_focused_plan_compilation_artifact"]
        ),
        source_decomposition_bundle_id=str(
            payload["source_decomposition_bundle_id"]
        ),
        source_decomposition_bundle_artifact=dict(
            payload["source_decomposition_bundle_artifact"]
        ),
        source_decomposition_graph_id=str(
            payload["source_decomposition_graph_id"]
        ),
        source_decomposition_review_id=str(
            payload["source_decomposition_review_id"]
        ),
        source_decomposition_retrieval_id=str(
            payload["source_decomposition_retrieval_id"]
        ),
        source_plan_graph_id=str(payload["source_plan_graph_id"]),
        source_plan_review_id=str(payload["source_plan_review_id"]),
        source_plan_retrieval_id=str(payload["source_plan_retrieval_id"]),
        registry_version=str(payload["registry_version"]),
        selection_policy_registry_sha256=str(
            payload["selection_policy_registry_sha256"]
        ),
        playbook_registry_sha256=str(payload["playbook_registry_sha256"]),
        supported_change_domain=str(payload["supported_change_domain"]),
        selection_decisions=tuple(
            ReplanSelectionDecision(
                node_id=str(item["node_id"]),
                capability_class=str(item["capability_class"]),
                source_capability_id=str(item["source_capability_id"]),
                source_version=str(item["source_version"]),
                selected_capability_id=str(item["selected_capability_id"]),
                selected_version=str(item["selected_version"]),
                selected_maturity=str(item["selected_maturity"]),
                selected_requires_approval=bool(
                    item["selected_requires_approval"]
                ),
                selection_reason=str(item["selection_reason"]),
                changed=bool(item["changed"]),
            )
            for item in decisions
        ),
        fresh_candidate_plan=ResearchPlanGraph.from_dict(dict(plan)),
        fresh_candidate_plan_sha256=str(
            payload["fresh_candidate_plan_sha256"]
        ),
        change_summary=PlanChangeSummary.from_dict(dict(summary)),
        requested_experimental_approvals=tuple(
            str(item) for item in payload["requested_experimental_approvals"]
        ),
        authority_constraints={
            str(key): bool(value) for key, value in authority.items()
        },
        status=str(payload["status"]),
        next_stage=str(payload["next_stage"]),
    )


def _candidate_index(
    *,
    candidate: ReplanCandidate,
    persisted_at_utc: str,
    candidate_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "task_id": candidate.task_id,
        "replan_candidate_id": candidate.replan_candidate_id,
        "persisted_at_utc": persisted_at_utc,
        "source_readiness_packet_artifact": dict(
            candidate.readiness_packet_artifact
        ),
        "source_readiness_artifact_index_artifact": dict(
            candidate.readiness_artifact_index_artifact
        ),
        "source_recommendation_receipt_artifact": dict(
            candidate.recommendation_receipt_artifact
        ),
        "source_plan_artifact": dict(candidate.source_plan_artifact),
        "source_focused_plan_compilation_artifact": dict(
            candidate.source_focused_plan_compilation_artifact
        ),
        "source_decomposition_bundle_artifact": dict(
            candidate.source_decomposition_bundle_artifact
        ),
        "files": [dict(candidate_artifact)],
    }


def _candidate_id(payload: Mapping[str, Any]) -> str:
    identity = dict(payload)
    identity.pop("replan_candidate_id", None)
    return "replan_candidate_" + hashlib.sha256(
        _canonical_json(identity)
    ).hexdigest()[:20]


def _validate_identity(task_id: str, readiness_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id):
        raise ReplanCandidateError("Invalid bounded replan candidate task_id")
    if not _READINESS_ID.fullmatch(readiness_id):
        raise ReplanCandidateError(
            "Invalid replan_authoring_readiness_id"
        )


def _validate_candidate_identity(task_id: str, candidate_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id):
        raise ReplanCandidateError("Invalid bounded replan candidate task_id")
    if not _CANDIDATE_ID.fullmatch(candidate_id):
        raise ReplanCandidateError("Invalid replan_candidate_id")


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ReplanCandidateError(f"{field} must be a string")
    normalized = value.strip()
    if not normalized:
        raise ReplanCandidateError(f"{field} must not be empty")
    if len(normalized) > 2000:
        raise ReplanCandidateError(f"{field} is too long")
    return normalized


def _validate_persisted_at(value: Any) -> None:
    if not isinstance(value, str):
        raise ReplanCandidateError("persisted_at_utc must be a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ReplanCandidateError("persisted_at_utc is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ReplanCandidateError("persisted_at_utc must include a timezone")


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value
