"""Record one immutable researcher decision without creating a plan successor."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import tempfile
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
from pca_research_agent.planning.replan_candidate import ReplanCandidateError
from pca_research_agent.planning.replan_recommendation import (
    replan_denied_authority,
)
from pca_research_agent.planning.replan_review import (
    ReplanReviewBundle,
    ReplanReviewError,
    ReplanReviewStore,
    normalize_replan_actor_identity,
)
from pca_research_agent.planning.store import ResearchPlanStoreError
from pca_research_agent.resources import resource_root

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CANDIDATE_ID = re.compile(r"^replan_candidate_[0-9a-f]{20}$")
_REVIEW_ID = re.compile(r"^replan_review_[0-9a-f]{20}$")
_DECISION_ID = re.compile(r"^replan_decision_[0-9a-f]{20}$")
_DECISION_FILENAME = "replan_researcher_decision.json"
_INDEX_FILENAME = "artifact_index.json"
_EXPECTED_FILENAMES = {_DECISION_FILENAME, _INDEX_FILENAME}
_ACTIONS = {
    "APPROVE_FOR_REPLANNER_VALIDATION": (
        "REPLAN_SUCCESSOR_VALIDATION_REQUIRED",
        "REPLAN_SUCCESSOR_AUTHORIZATION",
    ),
    "REQUEST_CANDIDATE_REVISION": (
        "REPLAN_CANDIDATE_REVISION_REQUIRED",
        "BOUNDED_REPLAN_CANDIDATE_AUTHORING",
    ),
    "REJECT_CANDIDATE": (
        "REPLAN_CANDIDATE_REJECTED",
        "REPLAN_REFRESH_OR_RESEARCHER_INPUT_REQUIRED",
    ),
}
_DECISION_SCHEMA_VERSIONS = {"1.0.0", "1.1.0"}
_LEGACY_APPROVAL_NEXT_STAGE = "REPLAN_SUCCESSOR_AUTHORIZATION_NOT_IMPLEMENTED"
_ALLOWED_APPROVED_REVIEW_STAGES = {
    ("1.0.0", "REPLAN_RESEARCHER_DECISION_NOT_IMPLEMENTED"),
    ("1.1.0", "REPLAN_RESEARCHER_DECISION"),
}


class ReplanResearcherDecisionError(RuntimeError):
    """Raised when a researcher decision cannot be trusted."""


def _validate_schema(payload: Mapping[str, Any], path: Path) -> None:
    try:
        _validate_authoring_schema(payload, path)
    except ReplanAuthoringReadinessError as error:
        raise ReplanResearcherDecisionError(
            f"Replan researcher decision failed schema validation: {path.name}"
        ) from error


@dataclass(frozen=True, slots=True)
class ReplanResearcherDecision:
    schema_version: str
    replan_researcher_decision_id: str
    task_id: str
    replan_candidate_id: str
    replan_review_id: str
    replan_review_sha256: str
    action: str
    researcher_id: str
    researcher_role: str
    decision_source: str
    decision_reason: str
    reviewed_full_source_and_candidate_plans: bool
    reviewed_change_summary: bool
    reviewed_selection_decisions: bool
    confirms_capability_reselection_only: bool
    confirms_scope_endpoints_dependencies_unchanged: bool
    approved_experimental_capabilities: tuple[str, ...]
    authority_constraints: dict[str, bool]
    status: str
    next_stage: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["approved_experimental_capabilities"] = list(
            self.approved_experimental_capabilities
        )
        return payload


@dataclass(frozen=True, slots=True)
class ReplanResearcherDecisionBundle:
    task_id: str
    replan_researcher_decision_id: str
    replan_review_id: str
    decision: ReplanResearcherDecision
    artifact_index: dict[str, Any]
    decision_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class ReplanResearcherDecisionCompiler:
    """Validate a human decision against one exact approved review."""

    def __init__(self, schema_root: Path | None = None) -> None:
        self._schema_root = schema_root or (
            resource_root() / "schemas"
        )

    def compile(
        self,
        *,
        review_bundle: ReplanReviewBundle,
        action: str,
        researcher_id: str,
        decision_reason: str,
        reviewed_full_source_and_candidate_plans: bool,
        reviewed_change_summary: bool,
        reviewed_selection_decisions: bool,
        confirms_capability_reselection_only: bool,
        confirms_scope_endpoints_dependencies_unchanged: bool,
        approved_experimental_capabilities: Sequence[str] = (),
        decision_source: str = "CODEX_HOST",
        schema_version: str = "1.1.0",
    ) -> ReplanResearcherDecision:
        review = review_bundle.review
        if (
            review.overall_verdict != "APPROVE"
            or review.status != "RESEARCHER_REPLAN_DECISION_REQUIRED"
            or (review.schema_version, review.next_stage)
            not in _ALLOWED_APPROVED_REVIEW_STAGES
        ):
            raise ReplanResearcherDecisionError(
                "Researcher decision requires an independently approved review"
            )
        normalized_action = str(action).strip().upper()
        if normalized_action not in _ACTIONS:
            raise ReplanResearcherDecisionError("Invalid researcher decision action")
        if schema_version not in _DECISION_SCHEMA_VERSIONS:
            raise ReplanResearcherDecisionError(
                "Unsupported researcher decision schema version"
            )
        researcher = _required_text(researcher_id, "researcher_id")
        reason = _required_text(decision_reason, "decision_reason")
        if decision_source != "CODEX_HOST":
            raise ReplanResearcherDecisionError(
                "v0 researcher decision only accepts CODEX_HOST provenance"
            )
        identities = {
            normalize_replan_actor_identity(
                str(review_bundle.packet["candidate_authored_by"])
            ),
            normalize_replan_actor_identity(review.reviewer_id),
        }
        if normalize_replan_actor_identity(researcher) in identities:
            raise ReplanResearcherDecisionError(
                "Researcher must differ from candidate author and independent reviewer"
            )
        approvals = tuple(
            sorted(
                _normalize_text_list(
                    approved_experimental_capabilities,
                    "approved_experimental_capabilities",
                )
            )
        )
        attestations = (
            reviewed_full_source_and_candidate_plans,
            reviewed_change_summary,
            reviewed_selection_decisions,
            confirms_capability_reselection_only,
            confirms_scope_endpoints_dependencies_unchanged,
        )
        if normalized_action == "APPROVE_FOR_REPLANNER_VALIDATION":
            if not all(value is True for value in attestations):
                raise ReplanResearcherDecisionError(
                    "Approval requires every researcher attestation"
                )
            required = tuple(sorted(review.requested_experimental_approvals))
            if tuple(sorted(approvals)) != required:
                raise ReplanResearcherDecisionError(
                    "Experimental approvals must exactly match the reviewed request"
                )
        elif approvals:
            raise ReplanResearcherDecisionError(
                "Non-approval decisions cannot grant experimental approvals"
            )
        status, next_stage = _ACTIONS[normalized_action]
        if (
            schema_version == "1.0.0"
            and normalized_action == "APPROVE_FOR_REPLANNER_VALIDATION"
        ):
            next_stage = _LEGACY_APPROVAL_NEXT_STAGE
        review_content = _canonical_json(review.to_dict()) + b"\n"
        base = {
            "schema_version": schema_version,
            "task_id": review.task_id,
            "replan_candidate_id": review.replan_candidate_id,
            "replan_review_id": review.replan_review_id,
            "replan_review_sha256": hashlib.sha256(review_content).hexdigest(),
            "action": normalized_action,
            "researcher_id": researcher,
            "researcher_role": "RESEARCHER_DECISION_MAKER",
            "decision_source": decision_source,
            "decision_reason": reason,
            "reviewed_full_source_and_candidate_plans": (
                reviewed_full_source_and_candidate_plans
            ),
            "reviewed_change_summary": reviewed_change_summary,
            "reviewed_selection_decisions": reviewed_selection_decisions,
            "confirms_capability_reselection_only": (
                confirms_capability_reselection_only
            ),
            "confirms_scope_endpoints_dependencies_unchanged": (
                confirms_scope_endpoints_dependencies_unchanged
            ),
            "approved_experimental_capabilities": list(approvals),
            "authority_constraints": replan_denied_authority(),
            "status": status,
            "next_stage": next_stage,
        }
        decision_id = "replan_decision_" + hashlib.sha256(
            _canonical_json(base)
        ).hexdigest()[:20]
        decision = _decision_from_payload(
            {"replan_researcher_decision_id": decision_id, **base}
        )
        _validate_schema(
            decision.to_dict(),
            self._schema_root / "replan_researcher_decision.schema.json",
        )
        return decision

    def verify(
        self,
        *,
        review_bundle: ReplanReviewBundle,
        decision: ReplanResearcherDecision,
    ) -> ReplanResearcherDecision:
        rebuilt = self.compile(
            review_bundle=review_bundle,
            action=decision.action,
            researcher_id=decision.researcher_id,
            decision_reason=decision.decision_reason,
            reviewed_full_source_and_candidate_plans=(
                decision.reviewed_full_source_and_candidate_plans
            ),
            reviewed_change_summary=decision.reviewed_change_summary,
            reviewed_selection_decisions=decision.reviewed_selection_decisions,
            confirms_capability_reselection_only=(
                decision.confirms_capability_reselection_only
            ),
            confirms_scope_endpoints_dependencies_unchanged=(
                decision.confirms_scope_endpoints_dependencies_unchanged
            ),
            approved_experimental_capabilities=(
                decision.approved_experimental_capabilities
            ),
            decision_source=decision.decision_source,
            schema_version=decision.schema_version,
        )
        if rebuilt != decision:
            raise ReplanResearcherDecisionError(
                "Researcher decision differs from deterministic validation"
            )
        return decision


class ReplanResearcherDecisionStore:
    """Persist one final decision per exact review without successor authority."""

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
        self._compiler = ReplanResearcherDecisionCompiler(self._schema_root)

    def decide(
        self,
        *,
        task_id: str,
        replan_review_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        reviewed_full_source_and_candidate_plans: bool,
        reviewed_change_summary: bool,
        reviewed_selection_decisions: bool,
        confirms_capability_reselection_only: bool,
        confirms_scope_endpoints_dependencies_unchanged: bool,
        approved_experimental_capabilities: Sequence[str] = (),
        decision_source: str = "CODEX_HOST",
    ) -> ReplanResearcherDecisionBundle:
        try:
            _validate_path_identity(task_id, replan_review_id)
            review_store = self._review_store()
            review_bundle = review_store.verify_current(
                review_store.load(
                    task_id=task_id, replan_review_id=replan_review_id
                )
            )
            decision = self._compiler.compile(
                review_bundle=review_bundle,
                action=action,
                researcher_id=researcher_id,
                decision_reason=decision_reason,
                reviewed_full_source_and_candidate_plans=(
                    reviewed_full_source_and_candidate_plans
                ),
                reviewed_change_summary=reviewed_change_summary,
                reviewed_selection_decisions=reviewed_selection_decisions,
                confirms_capability_reselection_only=(
                    confirms_capability_reselection_only
                ),
                confirms_scope_endpoints_dependencies_unchanged=(
                    confirms_scope_endpoints_dependencies_unchanged
                ),
                approved_experimental_capabilities=(
                    approved_experimental_capabilities
                ),
                decision_source=decision_source,
            )
            return self.persist(review_bundle=review_bundle, decision=decision)
        except ReplanResearcherDecisionError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ReplanReviewError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanResearcherDecisionError(
                "Cannot record replan researcher decision"
            ) from error

    def persist(
        self,
        *,
        review_bundle: ReplanReviewBundle,
        decision: ReplanResearcherDecision,
    ) -> ReplanResearcherDecisionBundle:
        try:
            return self._persist(
                review_bundle=review_bundle,
                decision=decision,
            )
        except ReplanResearcherDecisionError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ReplanReviewError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanResearcherDecisionError(
                "Researcher decision storage integrity check failed"
            ) from error

    def _persist(
        self,
        *,
        review_bundle: ReplanReviewBundle,
        decision: ReplanResearcherDecision,
    ) -> ReplanResearcherDecisionBundle:
        current_review = self._review_store().verify_current(review_bundle)
        self._compiler.verify(
            review_bundle=current_review, decision=decision
        )
        task_id = decision.task_id
        review_id = decision.replan_review_id
        _validate_decision_identity(task_id, review_id, decision.replan_researcher_decision_id)
        _validate_candidate_path_identity(task_id, decision.replan_candidate_id)
        root = self._runs_root / task_id / "replan_authoring" / "decisions"
        _assert_private_directory(self._runs_root / task_id, within=self._runs_root)
        _ensure_private_directory(root, within=self._runs_root)
        target = root / decision.replan_candidate_id
        decision_content = _canonical_json(decision.to_dict()) + b"\n"
        decision_artifact = _artifact_reference(
            "replan_researcher_decision",
            (target / _DECISION_FILENAME).relative_to(self._runs_root).as_posix(),
            decision_content,
        )
        index = _artifact_index(
            review_bundle=current_review,
            decision=decision,
            decision_artifact=decision_artifact,
            persisted_at_utc=datetime.now(UTC).isoformat(),
        )
        _validate_schema(
            index,
            self._schema_root
            / "replan_researcher_decision_artifact_index.schema.json",
        )
        _validate_persisted_at(index["persisted_at_utc"])
        index_content = _canonical_json(index) + b"\n"
        with _FileLock(root / ".decisions.lock"):
            if target.exists():
                existing = self.load(
                    task_id=task_id,
                    replan_candidate_id=decision.replan_candidate_id,
                )
                if existing.decision != decision:
                    raise ReplanResearcherDecisionError(
                        "Candidate already has a different final researcher decision"
                    )
                return existing
            staging = Path(tempfile.mkdtemp(prefix=".decision_staging_", dir=root))
            os.chmod(staging, 0o700)
            try:
                _write_private(staging / _DECISION_FILENAME, decision_content)
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                staged_decision, staged_decision_content = _read_private_json(
                    staging / _DECISION_FILENAME
                )
                staged_index, staged_index_content = _read_private_json(
                    staging / _INDEX_FILENAME
                )
                if (
                    staged_decision != decision.to_dict()
                    or staged_decision_content != decision_content
                    or staged_index != index
                    or staged_index_content != index_content
                ):
                    raise ReplanResearcherDecisionError(
                        "Staged researcher decision differs before publication"
                    )
                self._verify_historical(
                    review_bundle=current_review, decision=decision
                )
                os.rename(staging, target)
                _fsync_directory(root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load(
                        task_id=task_id,
                        replan_candidate_id=decision.replan_candidate_id,
                    )
                    if existing.decision != decision:
                        raise ReplanResearcherDecisionError(
                            "Candidate already has a different final researcher decision"
                        ) from error
                    return existing
                raise ReplanResearcherDecisionError(
                    "Cannot persist researcher decision"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load(
            task_id=task_id,
            replan_candidate_id=decision.replan_candidate_id,
        )

    def load(
        self, *, task_id: str, replan_candidate_id: str
    ) -> ReplanResearcherDecisionBundle:
        try:
            _validate_candidate_path_identity(task_id, replan_candidate_id)
            target = self._target(task_id, replan_candidate_id)
            _assert_private_directory(target, within=self._runs_root)
            names = {item.name for item in target.iterdir()}
            if names != _EXPECTED_FILENAMES:
                raise ReplanResearcherDecisionError(
                    "Researcher decision bundle contains unindexed or missing files"
                )
            payload, decision_content = _read_private_json(
                target / _DECISION_FILENAME
            )
            index, index_content = _read_private_json(target / _INDEX_FILENAME)
            _validate_schema(
                payload,
                self._schema_root / "replan_researcher_decision.schema.json",
            )
            _validate_schema(
                index,
                self._schema_root
                / "replan_researcher_decision_artifact_index.schema.json",
            )
            if (
                decision_content != _canonical_json(payload) + b"\n"
                or index_content != _canonical_json(index) + b"\n"
            ):
                raise ReplanResearcherDecisionError(
                    "Researcher decision bundle is not canonical JSON"
                )
            decision = _decision_from_payload(payload)
            _validate_decision_identity(
                task_id,
                decision.replan_review_id,
                decision.replan_researcher_decision_id,
            )
            if (
                decision.task_id != task_id
                or decision.replan_candidate_id != replan_candidate_id
                or _decision_id(payload) != decision.replan_researcher_decision_id
                or index["task_id"] != task_id
                or index["replan_candidate_id"] != replan_candidate_id
                or index["replan_researcher_decision_id"]
                != decision.replan_researcher_decision_id
            ):
                raise ReplanResearcherDecisionError(
                    "Researcher decision identity does not match its path"
                )
            review_bundle = self._review_store().load(
                task_id=task_id,
                replan_review_id=decision.replan_review_id,
            )
            self._verify_historical(
                review_bundle=review_bundle, decision=decision
            )
            decision_artifact = _artifact_reference(
                "replan_researcher_decision",
                (target / _DECISION_FILENAME)
                .relative_to(self._runs_root)
                .as_posix(),
                decision_content,
            )
            expected_index = _artifact_index(
                review_bundle=review_bundle,
                decision=decision,
                decision_artifact=decision_artifact,
                persisted_at_utc=str(index["persisted_at_utc"]),
            )
            _validate_persisted_at(index["persisted_at_utc"])
            if index != expected_index:
                raise ReplanResearcherDecisionError(
                    "Researcher decision Artifact Index failed integrity check"
                )
            index_artifact = _artifact_reference(
                "replan_researcher_decision_artifact_index",
                (target / _INDEX_FILENAME).relative_to(self._runs_root).as_posix(),
                index_content,
            )
            return ReplanResearcherDecisionBundle(
                task_id=task_id,
                replan_researcher_decision_id=(
                    decision.replan_researcher_decision_id
                ),
                replan_review_id=decision.replan_review_id,
                decision=decision,
                artifact_index=index,
                decision_artifact=decision_artifact,
                artifact_index_artifact=index_artifact,
            )
        except ReplanResearcherDecisionError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ReplanReviewError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanResearcherDecisionError(
                "Researcher decision storage integrity check failed"
            ) from error

    def verify_current(
        self, bundle: ReplanResearcherDecisionBundle
    ) -> ReplanResearcherDecisionBundle:
        try:
            reloaded = self.load(
                task_id=bundle.task_id,
                replan_candidate_id=bundle.decision.replan_candidate_id,
            )
            if reloaded != bundle:
                raise ReplanResearcherDecisionError(
                    "Current verification input differs from immutable decision"
                )
            review_store = self._review_store()
            review_bundle = review_store.verify_current(
                review_store.load(
                    task_id=bundle.task_id,
                    replan_review_id=bundle.replan_review_id,
                )
            )
            self._compiler.verify(
                review_bundle=review_bundle, decision=bundle.decision
            )
            return reloaded
        except ReplanResearcherDecisionError:
            raise
        except (
            ReplanAuthoringReadinessError,
            ReplanCandidateError,
            ReplanReviewError,
            ResearchPlanStoreError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanResearcherDecisionError(
                "Current researcher decision verification failed"
            ) from error

    def _verify_historical(
        self,
        *,
        review_bundle: ReplanReviewBundle,
        decision: ReplanResearcherDecision,
    ) -> None:
        self._compiler.verify(
            review_bundle=review_bundle, decision=decision
        )

    def _review_store(self) -> ReplanReviewStore:
        return ReplanReviewStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )

    def _target(self, task_id: str, candidate_id: str) -> Path:
        return (
            self._runs_root
            / task_id
            / "replan_authoring"
            / "decisions"
            / candidate_id
        )


def replan_researcher_decision_from_payload(
    *,
    review_bundle: ReplanReviewBundle,
    payload: Mapping[str, Any],
) -> ReplanResearcherDecision:
    try:
        return ReplanResearcherDecisionCompiler().compile(
            review_bundle=review_bundle,
            action=str(payload["action"]),
            researcher_id=str(payload["researcher_id"]),
            decision_reason=str(payload["decision_reason"]),
            reviewed_full_source_and_candidate_plans=_required_bool(
                payload["reviewed_full_source_and_candidate_plans"],
                "reviewed_full_source_and_candidate_plans",
            ),
            reviewed_change_summary=_required_bool(
                payload["reviewed_change_summary"], "reviewed_change_summary"
            ),
            reviewed_selection_decisions=_required_bool(
                payload["reviewed_selection_decisions"],
                "reviewed_selection_decisions",
            ),
            confirms_capability_reselection_only=_required_bool(
                payload["confirms_capability_reselection_only"],
                "confirms_capability_reselection_only",
            ),
            confirms_scope_endpoints_dependencies_unchanged=_required_bool(
                payload["confirms_scope_endpoints_dependencies_unchanged"],
                "confirms_scope_endpoints_dependencies_unchanged",
            ),
            approved_experimental_capabilities=payload.get(
                "approved_experimental_capabilities", []
            ),
            decision_source=str(payload.get("decision_source", "CODEX_HOST")),
        )
    except ReplanResearcherDecisionError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ReplanResearcherDecisionError(
            "Malformed researcher decision submission"
        ) from error


def _decision_from_payload(payload: Mapping[str, Any]) -> ReplanResearcherDecision:
    return ReplanResearcherDecision(
        schema_version=str(payload["schema_version"]),
        replan_researcher_decision_id=str(
            payload["replan_researcher_decision_id"]
        ),
        task_id=str(payload["task_id"]),
        replan_candidate_id=str(payload["replan_candidate_id"]),
        replan_review_id=str(payload["replan_review_id"]),
        replan_review_sha256=str(payload["replan_review_sha256"]),
        action=str(payload["action"]),
        researcher_id=str(payload["researcher_id"]),
        researcher_role=str(payload["researcher_role"]),
        decision_source=str(payload["decision_source"]),
        decision_reason=str(payload["decision_reason"]),
        reviewed_full_source_and_candidate_plans=bool(
            payload["reviewed_full_source_and_candidate_plans"]
        ),
        reviewed_change_summary=bool(payload["reviewed_change_summary"]),
        reviewed_selection_decisions=bool(payload["reviewed_selection_decisions"]),
        confirms_capability_reselection_only=bool(
            payload["confirms_capability_reselection_only"]
        ),
        confirms_scope_endpoints_dependencies_unchanged=bool(
            payload["confirms_scope_endpoints_dependencies_unchanged"]
        ),
        approved_experimental_capabilities=tuple(
            payload["approved_experimental_capabilities"]
        ),
        authority_constraints=dict(payload["authority_constraints"]),
        status=str(payload["status"]),
        next_stage=str(payload["next_stage"]),
    )


def _artifact_index(
    *,
    review_bundle: ReplanReviewBundle,
    decision: ReplanResearcherDecision,
    decision_artifact: Mapping[str, Any],
    persisted_at_utc: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "task_id": decision.task_id,
        "replan_researcher_decision_id": (
            decision.replan_researcher_decision_id
        ),
        "replan_review_id": decision.replan_review_id,
        "replan_candidate_id": decision.replan_candidate_id,
        "persisted_at_utc": persisted_at_utc,
        "source_review_packet_artifact": dict(review_bundle.packet_artifact),
        "source_review_artifact": dict(review_bundle.review_artifact),
        "source_review_artifact_index_artifact": dict(
            review_bundle.artifact_index_artifact
        ),
        "source_candidate_artifact": dict(
            review_bundle.artifact_index["source_candidate_artifact"]
        ),
        "source_plan_artifact": dict(
            review_bundle.artifact_index["source_plan_artifact"]
        ),
        "files": [dict(decision_artifact)],
    }


def _decision_id(payload: Mapping[str, Any]) -> str:
    identity = dict(payload)
    identity.pop("replan_researcher_decision_id", None)
    return "replan_decision_" + hashlib.sha256(
        _canonical_json(identity)
    ).hexdigest()[:20]


def _normalize_text_list(values: Sequence[str], field: str) -> tuple[str, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ReplanResearcherDecisionError(f"{field} must be a string array")
    normalized = tuple(_required_text(value, field) for value in values)
    if len(set(normalized)) != len(normalized) or len(normalized) > 64:
        raise ReplanResearcherDecisionError(
            f"{field} contains duplicates or too many entries"
        )
    return normalized


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ReplanResearcherDecisionError(f"{field} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > 2000:
        raise ReplanResearcherDecisionError(
            f"{field} must contain 1-2000 characters"
        )
    return normalized


def _required_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ReplanResearcherDecisionError(f"{field} must be a boolean")
    return value


def _validate_persisted_at(value: Any) -> None:
    if not isinstance(value, str):
        raise ReplanResearcherDecisionError(
            "persisted_at_utc must be a timestamp"
        )
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ReplanResearcherDecisionError(
            "persisted_at_utc is invalid"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ReplanResearcherDecisionError(
            "persisted_at_utc must include a timezone"
        )


def _validate_path_identity(task_id: str, review_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _REVIEW_ID.fullmatch(review_id):
        raise ReplanResearcherDecisionError(
            "Invalid replan researcher decision path identity"
        )


def _validate_candidate_path_identity(task_id: str, candidate_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _CANDIDATE_ID.fullmatch(candidate_id):
        raise ReplanResearcherDecisionError(
            "Invalid replan researcher decision candidate path identity"
        )


def _validate_decision_identity(
    task_id: str, review_id: str, decision_id: str
) -> None:
    _validate_path_identity(task_id, review_id)
    if not _DECISION_ID.fullmatch(decision_id):
        raise ReplanResearcherDecisionError(
            "Invalid replan researcher decision identity"
        )
