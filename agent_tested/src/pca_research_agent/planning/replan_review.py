"""Prepare and persist independent review of bounded replan candidates."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.planning.replan_authoring import (
    ReplanAuthoringReadinessError,
    _artifact_reference,
    _assert_private_directory,
    _canonical_json,
    _ensure_private_directory,
    _FileLock,
    _fsync_directory,
    _read_private_json,
    _write_private,
)
from pca_research_agent.planning.replan_authoring import (
    _validate_schema as _validate_authoring_schema,
)
from pca_research_agent.planning.replan_candidate import (
    ReplanCandidateBundle,
    ReplanCandidateError,
    ReplanCandidateStore,
)
from pca_research_agent.planning.replan_recommendation import (
    replan_denied_authority,
)
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from pca_research_agent.resources import resource_root

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CANDIDATE_ID = re.compile(r"^replan_candidate_[0-9a-f]{20}$")
_PACKET_ID = re.compile(r"^replan_review_packet_[0-9a-f]{20}$")
_REVIEW_ID = re.compile(r"^replan_review_[0-9a-f]{20}$")
_PACKET_FILENAME = "replan_review_packet.json"
_REVIEW_FILENAME = "replan_review.json"
_INDEX_FILENAME = "artifact_index.json"
_EXPECTED_FILENAMES = {_PACKET_FILENAME, _REVIEW_FILENAME, _INDEX_FILENAME}

REPLAN_REVIEW_DIMENSIONS = (
    "TRIGGER_RESPONSIVENESS",
    "SCIENTIFIC_SCOPE_PRESERVATION",
    "CAPABILITY_APPLICABILITY",
    "DEPENDENCY_AND_VALIDATOR_INTEGRITY",
    "EXPERIMENTAL_APPROVAL_BOUNDARY",
    "RERUN_AND_INHERITANCE_SAFETY",
    "LIMITATION_VISIBILITY",
    "PROVENANCE_AND_CURRENTNESS",
)
_ALLOWED_CANDIDATE_STAGES = {
    ("1.0.0", "REPLAN_INDEPENDENT_REVIEW_NOT_IMPLEMENTED"),
    ("1.1.0", "REPLAN_INDEPENDENT_REVIEW"),
}


class ReplanReviewError(RuntimeError):
    """Raised when an independent replan review cannot be trusted."""


def _validate_schema(payload: Mapping[str, Any], path: Path) -> None:
    try:
        _validate_authoring_schema(payload, path)
    except ReplanAuthoringReadinessError as error:
        raise ReplanReviewError(
            f"Replan review Artifact failed schema validation: {path.name}"
        ) from error


@dataclass(frozen=True, slots=True)
class ReplanDimensionReview:
    dimension: str
    verdict: str
    rationale: str
    affected_work_node_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReplanReview:
    schema_version: str
    replan_review_id: str
    replan_review_packet_id: str
    review_packet_sha256: str
    task_id: str
    replan_candidate_id: str
    reviewer_id: str
    reviewer_role: str
    review_source: str
    overall_verdict: str
    review_summary: str
    dimension_reviews: tuple[ReplanDimensionReview, ...]
    critical_issues: tuple[str, ...]
    revision_instructions: tuple[str, ...]
    requested_experimental_approvals: tuple[str, ...]
    authority_constraints: dict[str, bool]
    status: str
    next_stage: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["dimension_reviews"] = [
            {
                **asdict(item),
                "affected_work_node_ids": list(item.affected_work_node_ids),
            }
            for item in self.dimension_reviews
        ]
        payload["critical_issues"] = list(self.critical_issues)
        payload["revision_instructions"] = list(self.revision_instructions)
        payload["requested_experimental_approvals"] = list(
            self.requested_experimental_approvals
        )
        return payload


@dataclass(frozen=True, slots=True)
class ReplanReviewBundle:
    task_id: str
    replan_review_id: str
    packet: dict[str, Any]
    review: ReplanReview
    artifact_index: dict[str, Any]
    packet_artifact: dict[str, Any]
    review_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class ReplanReviewPacketBuilder:
    """Build the exact source-to-candidate packet for an independent reviewer."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )
        self._schema_root = resource_root() / "schemas"

    def build(self, *, task_id: str, replan_candidate_id: str) -> dict[str, Any]:
        try:
            return self._build(
                task_id=task_id, replan_candidate_id=replan_candidate_id
            )
        except ReplanReviewError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanReviewError(
                "Cannot prepare independent replan review packet"
            ) from error

    def _build(self, *, task_id: str, replan_candidate_id: str) -> dict[str, Any]:
        store = ReplanCandidateStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        bundle = store.verify_current(
            store.load(task_id=task_id, replan_candidate_id=replan_candidate_id)
        )
        return self.build_historical(bundle)

    def build_historical(self, bundle: ReplanCandidateBundle) -> dict[str, Any]:
        try:
            return self._build_historical(bundle)
        except ReplanReviewError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanReviewError(
                "Cannot prepare review packet from frozen candidate"
            ) from error

    def _build_historical(self, bundle: ReplanCandidateBundle) -> dict[str, Any]:
        candidate = bundle.candidate
        if (
            candidate.status != "INDEPENDENT_REPLAN_REVIEW_REQUIRED"
            or (candidate.schema_version, candidate.next_stage)
            not in _ALLOWED_CANDIDATE_STAGES
        ):
            raise ReplanReviewError(
                "Candidate is not at an admissible independent-review stage"
            )
        source_plan = ResearchPlanStore(self._runs_root).load(
            task_id=candidate.task_id,
            plan_id=candidate.source_plan_id,
        )
        source_content = _canonical_json(source_plan.to_dict()) + b"\n"
        if (
            hashlib.sha256(source_content).hexdigest()
            != candidate.source_plan_sha256
            or source_plan.plan_version != candidate.source_plan_version
        ):
            raise ReplanReviewError("Review source plan differs from the candidate")
        candidate_payload = candidate.to_dict()
        base = {
            "schema_version": "1.1.0",
            "task_id": candidate.task_id,
            "replan_candidate_id": candidate.replan_candidate_id,
            "candidate_artifact": dict(bundle.candidate_artifact),
            "candidate_artifact_index_artifact": dict(
                bundle.artifact_index_artifact
            ),
            "candidate_authored_by": candidate.authored_by,
            "candidate_schema_version": candidate.schema_version,
            "candidate_status": candidate.status,
            "candidate_next_stage": candidate.next_stage,
            "legacy_candidate_admitted_for_review": (
                candidate.schema_version == "1.0.0"
            ),
            "replan_authoring_readiness_id": (
                candidate.replan_authoring_readiness_id
            ),
            "readiness_packet_artifact": dict(
                candidate.readiness_packet_artifact
            ),
            "readiness_artifact_index_artifact": dict(
                candidate.readiness_artifact_index_artifact
            ),
            "recommendation_call_id": candidate.recommendation_call_id,
            "recommendation_receipt_artifact": dict(
                candidate.recommendation_receipt_artifact
            ),
            "replan_snapshot_id": candidate.replan_snapshot_id,
            "source_plan_id": candidate.source_plan_id,
            "source_plan_version": candidate.source_plan_version,
            "source_plan_sha256": candidate.source_plan_sha256,
            "source_plan_artifact": dict(candidate.source_plan_artifact),
            "source_plan": source_plan.to_dict(),
            "source_last_event_id": candidate.source_last_event_id,
            "source_work_node_id": candidate.source_work_node_id,
            "trigger": candidate.trigger,
            "reason": candidate.reason,
            "source_focused_plan_compilation_id": (
                candidate.source_focused_plan_compilation_id
            ),
            "source_focused_plan_compilation_artifact": dict(
                candidate.source_focused_plan_compilation_artifact
            ),
            "source_decomposition_bundle_id": (
                candidate.source_decomposition_bundle_id
            ),
            "source_decomposition_bundle_artifact": dict(
                candidate.source_decomposition_bundle_artifact
            ),
            "source_decomposition_graph_id": (
                candidate.source_decomposition_graph_id
            ),
            "source_decomposition_review_id": (
                candidate.source_decomposition_review_id
            ),
            "source_decomposition_retrieval_id": (
                candidate.source_decomposition_retrieval_id
            ),
            "registry_version": candidate.registry_version,
            "selection_policy_registry_sha256": (
                candidate.selection_policy_registry_sha256
            ),
            "playbook_registry_sha256": (
                candidate.playbook_registry_sha256
            ),
            "supported_change_domain": candidate.supported_change_domain,
            "selection_decisions": candidate_payload["selection_decisions"],
            "fresh_candidate_plan": candidate_payload["fresh_candidate_plan"],
            "fresh_candidate_plan_sha256": (
                candidate.fresh_candidate_plan_sha256
            ),
            "change_summary": candidate_payload["change_summary"],
            "requested_experimental_approvals": list(
                candidate.requested_experimental_approvals
            ),
            "review_dimensions": list(REPLAN_REVIEW_DIMENSIONS),
            "authority_constraints": replan_denied_authority(),
            "status": "REPLAN_INDEPENDENT_REVIEW_READY",
            "next_stage": "REPLAN_INDEPENDENT_REVIEW_SUBMISSION",
            "review_instruction": (
                "Independently assess every fixed dimension against the full source "
                "and fresh candidate graphs. Approval only advances to a separate "
                "researcher decision; it cannot approve experimental Capabilities, "
                "create a successor, change scope, execute, or complete the task."
            ),
        }
        packet_id = "replan_review_packet_" + hashlib.sha256(
            _canonical_json(base)
        ).hexdigest()[:20]
        packet = {"replan_review_packet_id": packet_id, **base}
        _validate_schema(
            packet, self._schema_root / "replan_review_packet.schema.json"
        )
        _validate_plan_payloads(packet, self._schema_root)
        if _packet_id(packet) != packet_id:
            raise ReplanReviewError("Review packet content identity is invalid")
        return packet


class ReplanReviewer:
    """Validate one structured, independent review against an exact packet."""

    def __init__(self, schema_root: Path | None = None) -> None:
        self._schema_root = schema_root or (
            resource_root() / "schemas"
        )

    def review(
        self,
        *,
        packet: Mapping[str, Any],
        reviewer_id: str,
        overall_verdict: str,
        review_summary: str,
        dimension_reviews: Sequence[Mapping[str, Any]],
        critical_issues: Sequence[str] = (),
        revision_instructions: Sequence[str] = (),
        review_source: str = "CODEX_HOST",
        schema_version: str = "1.1.0",
    ) -> ReplanReview:
        packet_payload = dict(packet)
        _validate_schema(
            packet_payload,
            self._schema_root / "replan_review_packet.schema.json",
        )
        _validate_plan_payloads(packet_payload, self._schema_root)
        if (
            not _PACKET_ID.fullmatch(
                str(packet_payload["replan_review_packet_id"])
            )
            or _packet_id(packet_payload)
            != packet_payload["replan_review_packet_id"]
        ):
            raise ReplanReviewError("Review packet content identity is invalid")
        reviewer = _required_text(reviewer_id, "reviewer_id")
        if normalize_replan_actor_identity(reviewer) == normalize_replan_actor_identity(
            str(packet_payload["candidate_authored_by"])
        ):
            raise ReplanReviewError("Reviewer must be independent from candidate author")
        if review_source != "CODEX_HOST":
            raise ReplanReviewError("v0 replan review only accepts CODEX_HOST provenance")
        if schema_version not in {"1.0.0", "1.1.0"}:
            raise ReplanReviewError("Unsupported replan review schema_version")
        verdict = str(overall_verdict).strip().upper()
        if verdict not in {"APPROVE", "REVISE", "BLOCK"}:
            raise ReplanReviewError("Invalid overall_verdict")
        summary = _required_text(review_summary, "review_summary")
        dimensions = _parse_dimension_reviews(dimension_reviews, packet_payload)
        critical = _normalize_text_list(critical_issues, "critical_issues")
        revisions = _normalize_text_list(
            revision_instructions, "revision_instructions"
        )
        _validate_verdict_consistency(verdict, dimensions, critical, revisions)
        status, next_stage = {
            "APPROVE": (
                "RESEARCHER_REPLAN_DECISION_REQUIRED",
                (
                    "REPLAN_RESEARCHER_DECISION"
                    if schema_version == "1.1.0"
                    else "REPLAN_RESEARCHER_DECISION_NOT_IMPLEMENTED"
                ),
            ),
            "REVISE": (
                "REPLAN_CANDIDATE_REVISION_REQUIRED",
                "BOUNDED_REPLAN_CANDIDATE_AUTHORING",
            ),
            "BLOCK": (
                "REPLAN_CANDIDATE_BLOCKED",
                "REPLAN_REFRESH_OR_RESEARCHER_INPUT_REQUIRED",
            ),
        }[verdict]
        packet_sha256 = hashlib.sha256(
            _canonical_json(packet_payload) + b"\n"
        ).hexdigest()
        base = {
            "schema_version": schema_version,
            "replan_review_packet_id": packet_payload[
                "replan_review_packet_id"
            ],
            "review_packet_sha256": packet_sha256,
            "task_id": packet_payload["task_id"],
            "replan_candidate_id": packet_payload["replan_candidate_id"],
            "reviewer_id": reviewer,
            "reviewer_role": "INDEPENDENT_SCIENTIFIC_REVIEWER",
            "review_source": review_source,
            "overall_verdict": verdict,
            "review_summary": summary,
            "dimension_reviews": [
                {
                    **asdict(item),
                    "affected_work_node_ids": list(
                        item.affected_work_node_ids
                    ),
                }
                for item in dimensions
            ],
            "critical_issues": list(critical),
            "revision_instructions": list(revisions),
            "requested_experimental_approvals": list(
                packet_payload["requested_experimental_approvals"]
            ),
            "authority_constraints": replan_denied_authority(),
            "status": status,
            "next_stage": next_stage,
        }
        review_id = "replan_review_" + hashlib.sha256(
            _canonical_json(base)
        ).hexdigest()[:20]
        payload = {"replan_review_id": review_id, **base}
        _validate_schema(payload, self._schema_root / "replan_review.schema.json")
        return _review_from_payload(payload)

    def verify(
        self, *, packet: Mapping[str, Any], review: ReplanReview
    ) -> ReplanReview:
        rebuilt = self.review(
            packet=packet,
            reviewer_id=review.reviewer_id,
            overall_verdict=review.overall_verdict,
            review_summary=review.review_summary,
            dimension_reviews=review.to_dict()["dimension_reviews"],
            critical_issues=review.critical_issues,
            revision_instructions=review.revision_instructions,
            review_source=review.review_source,
            schema_version=review.schema_version,
        )
        if rebuilt != review:
            raise ReplanReviewError("Review differs from deterministic validation")
        return review


class ReplanReviewStore:
    """Persist one immutable review bundle without creating a plan successor."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )
        self._reviewer = ReplanReviewer(self._schema_root)

    def persist(
        self, *, packet: Mapping[str, Any], review: ReplanReview
    ) -> ReplanReviewBundle:
        try:
            return self._persist(packet=packet, review=review)
        except ReplanReviewError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanReviewError(
                "Replan review storage integrity check failed"
            ) from error

    def _persist(
        self, *, packet: Mapping[str, Any], review: ReplanReview
    ) -> ReplanReviewBundle:
        payload = dict(packet)
        candidate_store = self._candidate_store()
        candidate = candidate_store.verify_current(
            candidate_store.load(
                task_id=review.task_id,
                replan_candidate_id=review.replan_candidate_id,
            )
        )
        rebuilt_packet = self._packet_builder().build_historical(candidate)
        if rebuilt_packet != payload:
            raise ReplanReviewError("Review packet differs from current candidate")
        self._reviewer.verify(packet=payload, review=review)
        self._verify_historical(packet=payload, review=review, candidate=candidate)
        task_id = review.task_id
        review_id = review.replan_review_id
        _validate_identity(task_id, review.replan_candidate_id, review_id)
        root = self._runs_root / task_id / "replan_authoring" / "reviews"
        _assert_private_directory(self._runs_root / task_id, within=self._runs_root)
        _ensure_private_directory(root, within=self._runs_root)
        target = root / review_id
        packet_content = _canonical_json(payload) + b"\n"
        review_content = _canonical_json(review.to_dict()) + b"\n"
        packet_artifact = _artifact_reference(
            "replan_review_packet",
            (target / _PACKET_FILENAME).relative_to(self._runs_root).as_posix(),
            packet_content,
        )
        review_artifact = _artifact_reference(
            "replan_review",
            (target / _REVIEW_FILENAME).relative_to(self._runs_root).as_posix(),
            review_content,
        )
        index = _artifact_index(
            packet=payload,
            review=review,
            persisted_at_utc=datetime.now(UTC).isoformat(),
            candidate=candidate,
            packet_artifact=packet_artifact,
            review_artifact=review_artifact,
        )
        _validate_schema(
            index, self._schema_root / "replan_review_artifact_index.schema.json"
        )
        _validate_persisted_at(index.get("persisted_at_utc"))
        index_content = _canonical_json(index) + b"\n"
        with _FileLock(root / ".reviews.lock"):
            if target.exists():
                existing = self.load(task_id=task_id, replan_review_id=review_id)
                if existing.packet != payload or existing.review != review:
                    raise ReplanReviewError("Replan review ID collision")
                return existing
            staging = Path(
                tempfile.mkdtemp(prefix=".review_staging_", dir=root)
            )
            os.chmod(staging, 0o700)
            try:
                _write_private(staging / _PACKET_FILENAME, packet_content)
                _write_private(staging / _REVIEW_FILENAME, review_content)
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                staged_packet, staged_packet_content = _read_private_json(
                    staging / _PACKET_FILENAME
                )
                staged_review, staged_review_content = _read_private_json(
                    staging / _REVIEW_FILENAME
                )
                staged_index, staged_index_content = _read_private_json(
                    staging / _INDEX_FILENAME
                )
                if (
                    staged_packet != payload
                    or staged_packet_content != packet_content
                    or staged_review != review.to_dict()
                    or staged_review_content != review_content
                    or staged_index != index
                    or staged_index_content != index_content
                ):
                    raise ReplanReviewError(
                        "Staged replan review differs before publication"
                    )
                self._verify_historical(
                    packet=payload, review=review, candidate=candidate
                )
                os.rename(staging, target)
                _fsync_directory(root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load(task_id=task_id, replan_review_id=review_id)
                    if existing.packet != payload or existing.review != review:
                        raise ReplanReviewError("Replan review ID collision") from error
                    return existing
                raise ReplanReviewError("Cannot persist replan review") from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load(task_id=task_id, replan_review_id=review_id)

    def load(self, *, task_id: str, replan_review_id: str) -> ReplanReviewBundle:
        try:
            return self._load(
                task_id=task_id, replan_review_id=replan_review_id
            )
        except ReplanReviewError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanReviewError(
                "Replan review storage integrity check failed"
            ) from error

    def _load(
        self, *, task_id: str, replan_review_id: str
    ) -> ReplanReviewBundle:
        _validate_review_path_identity(task_id, replan_review_id)
        target = self._target(task_id, replan_review_id)
        _assert_private_directory(target, within=self._runs_root)
        try:
            names = {item.name for item in target.iterdir()}
        except OSError as error:
            raise ReplanReviewError("Cannot enumerate replan review bundle") from error
        if names != _EXPECTED_FILENAMES:
            raise ReplanReviewError(
                "Replan review bundle contains unindexed or missing files"
            )
        packet, packet_content = _read_private_json(target / _PACKET_FILENAME)
        review_payload, review_content = _read_private_json(
            target / _REVIEW_FILENAME
        )
        index, index_content = _read_private_json(target / _INDEX_FILENAME)
        _validate_schema(packet, self._schema_root / "replan_review_packet.schema.json")
        _validate_schema(
            review_payload, self._schema_root / "replan_review.schema.json"
        )
        _validate_schema(
            index, self._schema_root / "replan_review_artifact_index.schema.json"
        )
        if (
            packet_content != _canonical_json(packet) + b"\n"
            or review_content != _canonical_json(review_payload) + b"\n"
            or index_content != _canonical_json(index) + b"\n"
        ):
            raise ReplanReviewError("Replan review bundle is not canonical JSON")
        review = _review_from_payload(review_payload)
        if (
            packet["task_id"] != task_id
            or review.task_id != task_id
            or review.replan_review_id != replan_review_id
            or _review_id(review_payload) != replan_review_id
            or index["task_id"] != task_id
            or index["replan_review_id"] != replan_review_id
        ):
            raise ReplanReviewError("Replan review identity does not match its path")
        candidate = self._candidate_store().load(
            task_id=task_id, replan_candidate_id=review.replan_candidate_id
        )
        self._verify_historical(packet=packet, review=review, candidate=candidate)
        packet_artifact = _artifact_reference(
            "replan_review_packet",
            (target / _PACKET_FILENAME).relative_to(self._runs_root).as_posix(),
            packet_content,
        )
        review_artifact = _artifact_reference(
            "replan_review",
            (target / _REVIEW_FILENAME).relative_to(self._runs_root).as_posix(),
            review_content,
        )
        expected_index = _artifact_index(
            packet=packet,
            review=review,
            persisted_at_utc=str(index["persisted_at_utc"]),
            candidate=candidate,
            packet_artifact=packet_artifact,
            review_artifact=review_artifact,
        )
        if index != expected_index:
            raise ReplanReviewError("Replan review Artifact Index failed integrity check")
        index_artifact = _artifact_reference(
            "replan_review_artifact_index",
            (target / _INDEX_FILENAME).relative_to(self._runs_root).as_posix(),
            index_content,
        )
        return ReplanReviewBundle(
            task_id=task_id,
            replan_review_id=replan_review_id,
            packet=packet,
            review=review,
            artifact_index=index,
            packet_artifact=packet_artifact,
            review_artifact=review_artifact,
            artifact_index_artifact=index_artifact,
        )

    def verify_current(self, bundle: ReplanReviewBundle) -> ReplanReviewBundle:
        try:
            return self._verify_current(bundle)
        except ReplanReviewError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanReviewError(
                "Current replan review verification failed"
            ) from error

    def _verify_current(
        self, bundle: ReplanReviewBundle
    ) -> ReplanReviewBundle:
        reloaded = self.load(
            task_id=bundle.task_id, replan_review_id=bundle.replan_review_id
        )
        if reloaded != bundle:
            raise ReplanReviewError(
                "Current verification input differs from immutable replan review"
            )
        candidate_store = self._candidate_store()
        candidate = candidate_store.verify_current(
            candidate_store.load(
                task_id=bundle.task_id,
                replan_candidate_id=bundle.review.replan_candidate_id,
            )
        )
        if self._packet_builder().build_historical(candidate) != bundle.packet:
            raise ReplanReviewError("Review packet differs from current candidate")
        self._reviewer.verify(packet=bundle.packet, review=bundle.review)
        return reloaded

    def _verify_historical(
        self,
        *,
        packet: Mapping[str, Any],
        review: ReplanReview,
        candidate: ReplanCandidateBundle,
    ) -> None:
        rebuilt = self._packet_builder().build_historical(candidate)
        if rebuilt != dict(packet):
            raise ReplanReviewError("Review packet differs from frozen candidate")
        self._reviewer.verify(packet=packet, review=review)

    def _candidate_store(self) -> ReplanCandidateStore:
        return ReplanCandidateStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )

    def _packet_builder(self) -> ReplanReviewPacketBuilder:
        return ReplanReviewPacketBuilder(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )

    def _target(self, task_id: str, review_id: str) -> Path:
        target = (
            self._runs_root
            / task_id
            / "replan_authoring"
            / "reviews"
            / review_id
        ).absolute()
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise ReplanReviewError("Replan review path escapes runs root") from error
        return target


def replan_review_from_payload(
    *, packet: Mapping[str, Any], payload: Mapping[str, Any]
) -> ReplanReview:
    """Parse and deterministically validate the public review submission."""

    required = {
        "reviewer_id",
        "overall_verdict",
        "review_summary",
        "dimension_reviews",
    }
    optional = {"critical_issues", "revision_instructions"}
    if set(payload) - required - optional or required - set(payload):
        raise ReplanReviewError("Review submission fields are invalid")
    dimensions = payload["dimension_reviews"]
    if not isinstance(dimensions, list) or any(
        not isinstance(item, Mapping) for item in dimensions
    ):
        raise ReplanReviewError("dimension_reviews must be an object array")
    return ReplanReviewer().review(
        packet=packet,
        reviewer_id=payload["reviewer_id"],
        overall_verdict=payload["overall_verdict"],
        review_summary=payload["review_summary"],
        dimension_reviews=dimensions,
        critical_issues=payload.get("critical_issues", ()),
        revision_instructions=payload.get("revision_instructions", ()),
    )


def _parse_dimension_reviews(
    values: Sequence[Mapping[str, Any]], packet: Mapping[str, Any]
) -> tuple[ReplanDimensionReview, ...]:
    if isinstance(values, (str, bytes)):
        raise ReplanReviewError("dimension_reviews must be an object array")
    if len(values) != len(REPLAN_REVIEW_DIMENSIONS):
        raise ReplanReviewError("Every fixed review dimension is required exactly once")
    allowed_nodes = {
        str(item["work_node_id"])
        for graph_key in ("source_plan", "fresh_candidate_plan")
        for item in packet[graph_key]["nodes"]
    }
    parsed: list[ReplanDimensionReview] = []
    for item in values:
        if set(item) != {
            "dimension",
            "verdict",
            "rationale",
            "affected_work_node_ids",
        }:
            raise ReplanReviewError("Review dimension fields are invalid")
        dimension = str(item["dimension"])
        verdict = str(item["verdict"]).strip().upper()
        rationale = _required_text(item["rationale"], "rationale")
        affected_raw = item["affected_work_node_ids"]
        if not isinstance(affected_raw, list) or any(
            not isinstance(value, str) for value in affected_raw
        ):
            raise ReplanReviewError("affected_work_node_ids must be a string array")
        affected = tuple(sorted(set(affected_raw)))
        if len(affected) != len(affected_raw) or not set(affected) <= allowed_nodes:
            raise ReplanReviewError("Affected work nodes are duplicated or unknown")
        if verdict not in {"PASS", "REVISE", "BLOCK"}:
            raise ReplanReviewError("Invalid dimension verdict")
        parsed.append(
            ReplanDimensionReview(dimension, verdict, rationale, affected)
        )
    if {item.dimension for item in parsed} != set(REPLAN_REVIEW_DIMENSIONS):
        raise ReplanReviewError("Review dimensions differ from the fixed contract")
    if len({item.dimension for item in parsed}) != len(parsed):
        raise ReplanReviewError("Review dimensions must be unique")
    return tuple(sorted(parsed, key=lambda item: REPLAN_REVIEW_DIMENSIONS.index(item.dimension)))


def _validate_verdict_consistency(
    overall: str,
    dimensions: Sequence[ReplanDimensionReview],
    critical: Sequence[str],
    revisions: Sequence[str],
) -> None:
    verdicts = {item.verdict for item in dimensions}
    if overall == "APPROVE" and (verdicts != {"PASS"} or critical or revisions):
        raise ReplanReviewError("APPROVE requires all PASS and no issue instructions")
    if overall == "REVISE" and (
        "REVISE" not in verdicts or "BLOCK" in verdicts or not revisions
        or critical
    ):
        raise ReplanReviewError(
            "REVISE requires non-critical revision findings and instructions"
        )
    if overall == "BLOCK" and ("BLOCK" not in verdicts or not critical):
        raise ReplanReviewError("BLOCK requires a blocking dimension and critical issue")


def _normalize_text_list(values: Sequence[str], field: str) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ReplanReviewError(f"{field} must be a string array")
    normalized = tuple(_required_text(value, field) for value in values)
    if len(set(normalized)) != len(normalized) or len(normalized) > 64:
        raise ReplanReviewError(f"{field} contains duplicates or too many entries")
    return normalized


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ReplanReviewError(f"{field} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > 2000:
        raise ReplanReviewError(f"{field} must contain 1-2000 characters")
    return normalized


def _validate_persisted_at(value: Any) -> None:
    if not isinstance(value, str):
        raise ReplanReviewError("persisted_at_utc must be a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ReplanReviewError("persisted_at_utc is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ReplanReviewError("persisted_at_utc must include a timezone")


def normalize_replan_actor_identity(value: str) -> str:
    """Return the canonical comparison key for replan human actors."""

    normalized = unicodedata.normalize("NFKC", value)
    visible = "".join(
        character
        for character in normalized
        if unicodedata.category(character) != "Cf"
    )
    return " ".join(visible.split()).casefold()


def _review_from_payload(payload: Mapping[str, Any]) -> ReplanReview:
    dimensions = payload.get("dimension_reviews")
    if not isinstance(dimensions, list):
        raise ReplanReviewError("dimension_reviews must be an array")
    return ReplanReview(
        schema_version=str(payload["schema_version"]),
        replan_review_id=str(payload["replan_review_id"]),
        replan_review_packet_id=str(payload["replan_review_packet_id"]),
        review_packet_sha256=str(payload["review_packet_sha256"]),
        task_id=str(payload["task_id"]),
        replan_candidate_id=str(payload["replan_candidate_id"]),
        reviewer_id=str(payload["reviewer_id"]),
        reviewer_role=str(payload["reviewer_role"]),
        review_source=str(payload["review_source"]),
        overall_verdict=str(payload["overall_verdict"]),
        review_summary=str(payload["review_summary"]),
        dimension_reviews=tuple(
            ReplanDimensionReview(
                dimension=str(item["dimension"]),
                verdict=str(item["verdict"]),
                rationale=str(item["rationale"]),
                affected_work_node_ids=tuple(item["affected_work_node_ids"]),
            )
            for item in dimensions
        ),
        critical_issues=tuple(payload["critical_issues"]),
        revision_instructions=tuple(payload["revision_instructions"]),
        requested_experimental_approvals=tuple(
            payload["requested_experimental_approvals"]
        ),
        authority_constraints=dict(payload["authority_constraints"]),
        status=str(payload["status"]),
        next_stage=str(payload["next_stage"]),
    )


def _artifact_index(
    *,
    packet: Mapping[str, Any],
    review: ReplanReview,
    persisted_at_utc: str,
    candidate: ReplanCandidateBundle,
    packet_artifact: Mapping[str, Any],
    review_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "task_id": review.task_id,
        "replan_review_id": review.replan_review_id,
        "replan_review_packet_id": review.replan_review_packet_id,
        "replan_candidate_id": review.replan_candidate_id,
        "persisted_at_utc": persisted_at_utc,
        "source_candidate_artifact": dict(candidate.candidate_artifact),
        "source_candidate_artifact_index_artifact": dict(
            candidate.artifact_index_artifact
        ),
        "source_plan_artifact": dict(packet["source_plan_artifact"]),
        "files": [dict(packet_artifact), dict(review_artifact)],
    }


def _review_id(payload: Mapping[str, Any]) -> str:
    identity = dict(payload)
    identity.pop("replan_review_id", None)
    return "replan_review_" + hashlib.sha256(
        _canonical_json(identity)
    ).hexdigest()[:20]


def _packet_id(payload: Mapping[str, Any]) -> str:
    identity = dict(payload)
    identity.pop("replan_review_packet_id", None)
    return "replan_review_packet_" + hashlib.sha256(
        _canonical_json(identity)
    ).hexdigest()[:20]


def _validate_plan_payloads(
    packet: Mapping[str, Any], schema_root: Path
) -> None:
    for field in ("source_plan", "fresh_candidate_plan"):
        value = packet.get(field)
        if not isinstance(value, Mapping):
            raise ReplanReviewError(f"{field} must be an object")
        _validate_schema(
            value, schema_root / "research_plan_graph.schema.json"
        )


def _validate_identity(task_id: str, candidate_id: str, review_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _CANDIDATE_ID.fullmatch(candidate_id):
        raise ReplanReviewError("Invalid replan review task or candidate identity")
    if not _REVIEW_ID.fullmatch(review_id):
        raise ReplanReviewError("Invalid replan_review_id")


def _validate_review_path_identity(task_id: str, review_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _REVIEW_ID.fullmatch(review_id):
        raise ReplanReviewError("Invalid replan review path identity")
