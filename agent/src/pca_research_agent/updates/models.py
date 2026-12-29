"""Typed contracts for controlled Capability updates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class UpdateKind(StrEnum):
    TOOL_ADDITION = "TOOL_ADDITION"
    CAPABILITY_REVISION = "CAPABILITY_REVISION"
    CAPABILITY_ADDITION = "CAPABILITY_ADDITION"


class CandidateStatus(StrEnum):
    PROPOSED = "PROPOSED"
    PROMOTION_PENDING = "PROMOTION_PENDING"
    BLOCKED = "BLOCKED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class VerifierVisibility(StrEnum):
    PUBLIC = "PUBLIC"
    HIDDEN = "HIDDEN"
    REGRESSION = "REGRESSION"
    SECURITY = "SECURITY"


class VerifierStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"


class HumanDecision(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    relative_path: str
    sha256: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactReference:
        return cls(
            relative_path=str(payload["relative_path"]),
            sha256=str(payload["sha256"]),
        )


@dataclass(frozen=True, slots=True)
class CandidateProposal:
    schema_version: str
    task_id: str
    candidate_id: str
    created_at_utc: str
    submitted_by: str
    update_kind: UpdateKind
    target_capability_id: str
    current_capability_version: str
    proposed_capability_version: str
    candidate_name: str
    package_name: str
    package_version: str
    package_index_url: str
    distribution_filename: str
    distribution_sha256: str
    declared_license: str
    source_url: str
    purpose: str
    expected_benefits: tuple[str, ...]
    known_risks: tuple[str, ...]
    verifier_profile_id: str
    verifier_profile_sha256: str | None
    baseline_artifacts: tuple[ArtifactReference, ...]
    max_attempts: int
    status: CandidateStatus
    can_write_production_registry: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["update_kind"] = self.update_kind.value
        payload["status"] = self.status.value
        return _json_value(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CandidateProposal:
        return cls(
            schema_version=str(payload["schema_version"]),
            task_id=str(payload["task_id"]),
            candidate_id=str(payload["candidate_id"]),
            created_at_utc=str(payload["created_at_utc"]),
            submitted_by=str(payload["submitted_by"]),
            update_kind=UpdateKind(str(payload["update_kind"])),
            target_capability_id=str(payload["target_capability_id"]),
            current_capability_version=str(payload["current_capability_version"]),
            proposed_capability_version=str(payload["proposed_capability_version"]),
            candidate_name=str(payload["candidate_name"]),
            package_name=str(payload["package_name"]),
            package_version=str(payload["package_version"]),
            package_index_url=str(payload["package_index_url"]),
            distribution_filename=str(payload["distribution_filename"]),
            distribution_sha256=str(payload["distribution_sha256"]),
            declared_license=str(payload["declared_license"]),
            source_url=str(payload["source_url"]),
            purpose=str(payload["purpose"]),
            expected_benefits=tuple(str(item) for item in payload["expected_benefits"]),
            known_risks=tuple(str(item) for item in payload["known_risks"]),
            verifier_profile_id=str(payload["verifier_profile_id"]),
            verifier_profile_sha256=(
                str(payload["verifier_profile_sha256"])
                if payload.get("verifier_profile_sha256") is not None
                else None
            ),
            baseline_artifacts=tuple(
                ArtifactReference.from_dict(dict(item))
                for item in payload["baseline_artifacts"]
            ),
            max_attempts=int(payload["max_attempts"]),
            status=CandidateStatus(str(payload["status"])),
            can_write_production_registry=bool(
                payload["can_write_production_registry"]
            ),
        )


@dataclass(frozen=True, slots=True)
class VerifierResult:
    verifier_id: str
    visibility: VerifierVisibility
    status: VerifierStatus
    summary: str
    output_sha256: str
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["visibility"] = self.visibility.value
        payload["status"] = self.status.value
        if self.visibility is VerifierVisibility.HIDDEN:
            payload["metrics"] = {}
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> VerifierResult:
        metrics = payload["metrics"]
        if not isinstance(metrics, dict):
            raise TypeError("Verifier metrics must be an object")
        return cls(
            verifier_id=str(payload["verifier_id"]),
            visibility=VerifierVisibility(str(payload["visibility"])),
            status=VerifierStatus(str(payload["status"])),
            summary=str(payload["summary"]),
            output_sha256=str(payload["output_sha256"]),
            metrics=dict(metrics),
        )


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    schema_version: str
    task_id: str
    candidate_id: str
    attempt_id: str
    attempt_number: int
    proposal_sha256: str
    started_at_utc: str
    completed_at_utc: str
    isolated_environment: bool
    package_lock: ArtifactReference | None
    candidate_distribution: ArtifactReference | None
    verifier_results: tuple[VerifierResult, ...]
    production_registry_sha256_before: str
    production_registry_sha256_after: str
    status: CandidateStatus
    can_request_human_decision: bool
    can_write_production_registry: bool
    unresolved_risks: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["verifier_results"] = [
            result.to_dict() for result in self.verifier_results
        ]
        return _json_value(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CandidateEvaluation:
        return cls(
            schema_version=str(payload["schema_version"]),
            task_id=str(payload["task_id"]),
            candidate_id=str(payload["candidate_id"]),
            attempt_id=str(payload["attempt_id"]),
            attempt_number=int(payload["attempt_number"]),
            proposal_sha256=str(payload["proposal_sha256"]),
            started_at_utc=str(payload["started_at_utc"]),
            completed_at_utc=str(payload["completed_at_utc"]),
            isolated_environment=bool(payload["isolated_environment"]),
            package_lock=(
                ArtifactReference.from_dict(dict(payload["package_lock"]))
                if payload["package_lock"] is not None
                else None
            ),
            candidate_distribution=(
                ArtifactReference.from_dict(dict(payload["candidate_distribution"]))
                if payload["candidate_distribution"] is not None
                else None
            ),
            verifier_results=tuple(
                VerifierResult.from_dict(dict(item))
                for item in payload["verifier_results"]
            ),
            production_registry_sha256_before=str(
                payload["production_registry_sha256_before"]
            ),
            production_registry_sha256_after=str(
                payload["production_registry_sha256_after"]
            ),
            status=CandidateStatus(str(payload["status"])),
            can_request_human_decision=bool(payload["can_request_human_decision"]),
            can_write_production_registry=bool(
                payload["can_write_production_registry"]
            ),
            unresolved_risks=tuple(str(item) for item in payload["unresolved_risks"]),
        )


@dataclass(frozen=True, slots=True)
class CandidateReview:
    schema_version: str
    task_id: str
    candidate_id: str
    attempt_id: str
    review_id: str
    created_at_utc: str
    proposal_sha256: str
    evaluation_sha256: str
    target_descriptor: ArtifactReference
    verifier_summary: tuple[dict[str, str], ...]
    resolved_candidate_dependencies: tuple[str, ...]
    unresolved_risks: tuple[str, ...]
    recommendation: str
    required_human_checks: tuple[str, ...]
    can_enter_human_decision: bool
    can_write_production_registry: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CandidateReview:
        summaries = payload["verifier_summary"]
        if not isinstance(summaries, list) or any(
            not isinstance(item, dict) for item in summaries
        ):
            raise TypeError("verifier_summary must be an array of objects")
        return cls(
            schema_version=str(payload["schema_version"]),
            task_id=str(payload["task_id"]),
            candidate_id=str(payload["candidate_id"]),
            attempt_id=str(payload["attempt_id"]),
            review_id=str(payload["review_id"]),
            created_at_utc=str(payload["created_at_utc"]),
            proposal_sha256=str(payload["proposal_sha256"]),
            evaluation_sha256=str(payload["evaluation_sha256"]),
            target_descriptor=ArtifactReference.from_dict(
                dict(payload["target_descriptor"])
            ),
            verifier_summary=tuple(
                {str(key): str(value) for key, value in item.items()}
                for item in summaries
            ),
            resolved_candidate_dependencies=tuple(
                str(item) for item in payload["resolved_candidate_dependencies"]
            ),
            unresolved_risks=tuple(str(item) for item in payload["unresolved_risks"]),
            recommendation=str(payload["recommendation"]),
            required_human_checks=tuple(
                str(item) for item in payload["required_human_checks"]
            ),
            can_enter_human_decision=bool(payload["can_enter_human_decision"]),
            can_write_production_registry=bool(
                payload["can_write_production_registry"]
            ),
        )


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    schema_version: str
    task_id: str
    candidate_id: str
    attempt_id: str
    evaluation_sha256: str
    review_id: str
    review_sha256: str
    decided_at_utc: str
    decided_by: str
    decision: HumanDecision
    justification: str
    status: CandidateStatus
    authorizes_registry_change: bool
    registry_change_completed: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["decision"] = self.decision.value
        payload["status"] = self.status.value
        return payload


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value
