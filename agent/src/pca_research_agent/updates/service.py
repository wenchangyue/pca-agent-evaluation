"""Fail-closed services for proposing, evaluating and deciding updates."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.updates.models import (
    ArtifactReference,
    CandidateEvaluation,
    CandidateProposal,
    CandidateReview,
    CandidateStatus,
    HumanDecision,
    PromotionDecision,
    UpdateKind,
    VerifierResult,
    VerifierStatus,
    VerifierVisibility,
)
from pca_research_agent.updates.store import (
    CandidateUpdateStore,
    CandidateUpdateStoreError,
    canonical_json_bytes,
    sha256_file,
)

PACKAGE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
PACKAGE_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,79}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ControlledUpdateError(RuntimeError):
    """Raised when a candidate violates lifecycle or integrity policy."""


@dataclass(frozen=True, slots=True)
class ProfileExecution:
    package_lock_path: Path | None
    candidate_distribution_path: Path | None
    verifier_results: tuple[VerifierResult, ...]
    unresolved_risks: tuple[str, ...]


class CandidateVerifierProfile(Protocol):
    profile_id: str

    def contract_sha256(self, *, project_root: Path) -> str: ...

    def run(
        self,
        *,
        proposal: CandidateProposal,
        attempt_directory: Path,
        project_root: Path,
        runs_root: Path,
        hidden_input: Path,
        hidden_reference: Path,
    ) -> ProfileExecution: ...


class CandidateBuilder:
    """Create a candidate proposal without touching the production Registry."""

    def __init__(
        self,
        *,
        store: CandidateUpdateStore,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._store = store
        self._registry = capability_registry or CapabilityRegistry()

    def propose(
        self,
        *,
        task_id: str,
        submitted_by: str,
        update_kind: UpdateKind,
        target_capability_id: str,
        current_capability_version: str,
        proposed_capability_version: str,
        candidate_name: str,
        package_name: str,
        package_version: str,
        package_index_url: str,
        distribution_filename: str,
        distribution_sha256: str,
        declared_license: str,
        source_url: str,
        purpose: str,
        expected_benefits: tuple[str, ...],
        known_risks: tuple[str, ...],
        verifier_profile_id: str,
        verifier_profile_sha256: str,
        baseline_artifacts: tuple[ArtifactReference, ...],
        max_attempts: int = 2,
    ) -> dict[str, object]:
        self._validate_request(
            submitted_by=submitted_by,
            target_capability_id=target_capability_id,
            current_capability_version=current_capability_version,
            proposed_capability_version=proposed_capability_version,
            candidate_name=candidate_name,
            package_name=package_name,
            package_version=package_version,
            package_index_url=package_index_url,
            distribution_filename=distribution_filename,
            distribution_sha256=distribution_sha256,
            declared_license=declared_license,
            source_url=source_url,
            purpose=purpose,
            expected_benefits=expected_benefits,
            known_risks=known_risks,
            verifier_profile_id=verifier_profile_id,
            verifier_profile_sha256=verifier_profile_sha256,
            baseline_artifacts=baseline_artifacts,
            max_attempts=max_attempts,
        )
        identity_payload = {
            "task_id": task_id,
            "update_kind": update_kind.value,
            "target_capability_id": target_capability_id,
            "current_capability_version": current_capability_version,
            "proposed_capability_version": proposed_capability_version,
            "package_name": package_name,
            "package_version": package_version,
            "distribution_sha256": distribution_sha256,
            "verifier_profile_id": verifier_profile_id,
            "verifier_profile_sha256": verifier_profile_sha256,
        }
        candidate_id = (
            "candidate_"
            + hashlib.sha256(canonical_json_bytes(identity_payload)).hexdigest()[:16]
        )
        proposal = CandidateProposal(
            schema_version="1.1.0",
            task_id=task_id,
            candidate_id=candidate_id,
            created_at_utc=datetime.now(UTC).isoformat(),
            submitted_by=submitted_by.strip(),
            update_kind=update_kind,
            target_capability_id=target_capability_id,
            current_capability_version=current_capability_version,
            proposed_capability_version=proposed_capability_version,
            candidate_name=candidate_name.strip(),
            package_name=package_name,
            package_version=package_version,
            package_index_url=package_index_url,
            distribution_filename=distribution_filename,
            distribution_sha256=distribution_sha256,
            declared_license=declared_license.strip(),
            source_url=source_url,
            purpose=purpose.strip(),
            expected_benefits=expected_benefits,
            known_risks=known_risks,
            verifier_profile_id=verifier_profile_id,
            verifier_profile_sha256=verifier_profile_sha256,
            baseline_artifacts=baseline_artifacts,
            max_attempts=max_attempts,
            status=CandidateStatus.PROPOSED,
            can_write_production_registry=False,
        )
        return self._store.persist_proposal(proposal)

    def _validate_request(
        self,
        *,
        submitted_by: str,
        target_capability_id: str,
        current_capability_version: str,
        proposed_capability_version: str,
        candidate_name: str,
        package_name: str,
        package_version: str,
        package_index_url: str,
        distribution_filename: str,
        distribution_sha256: str,
        declared_license: str,
        source_url: str,
        purpose: str,
        expected_benefits: tuple[str, ...],
        known_risks: tuple[str, ...],
        verifier_profile_id: str,
        verifier_profile_sha256: str,
        baseline_artifacts: tuple[ArtifactReference, ...],
        max_attempts: int,
    ) -> None:
        exact = [
            item
            for item in self._registry.capabilities()
            if item.capability_id == target_capability_id
            and item.version == current_capability_version
        ]
        if len(exact) != 1:
            raise ControlledUpdateError(
                "Target Capability and current version must exist exactly once"
            )
        if proposed_capability_version == current_capability_version:
            raise ControlledUpdateError("Proposed Capability version must be new")
        required_text = {
            "submitted_by": submitted_by,
            "candidate_name": candidate_name,
            "declared_license": declared_license,
            "purpose": purpose,
            "verifier_profile_id": verifier_profile_id,
        }
        if any(not value.strip() for value in required_text.values()):
            raise ControlledUpdateError("Candidate text fields must not be empty")
        if not PACKAGE_NAME_PATTERN.fullmatch(package_name):
            raise ControlledUpdateError("Invalid package_name")
        if not PACKAGE_VERSION_PATTERN.fullmatch(package_version):
            raise ControlledUpdateError("Invalid package_version")
        if (
            "/" in distribution_filename
            or "\\" in distribution_filename
            or not distribution_filename.endswith(".whl")
        ):
            raise ControlledUpdateError("Candidate distribution must be one wheel filename")
        if not SHA256_PATTERN.fullmatch(distribution_sha256):
            raise ControlledUpdateError("distribution_sha256 must be lowercase SHA-256")
        if not SHA256_PATTERN.fullmatch(verifier_profile_sha256):
            raise ControlledUpdateError(
                "verifier_profile_sha256 must be lowercase SHA-256"
            )
        _require_https(package_index_url, expected_host="pypi.org")
        _require_https(source_url)
        if not expected_benefits or not known_risks:
            raise ControlledUpdateError(
                "Candidate requires explicit expected benefits and known risks"
            )
        if not baseline_artifacts:
            raise ControlledUpdateError("Candidate requires immutable baseline Artifacts")
        if not 1 <= max_attempts <= 3:
            raise ControlledUpdateError("max_attempts must be between 1 and 3")


class ControlledUpdateEvaluator:
    """Run an allow-listed verifier profile without granting Registry writes."""

    def __init__(
        self,
        *,
        store: CandidateUpdateStore,
        project_root: Path,
        profiles: tuple[CandidateVerifierProfile, ...],
    ) -> None:
        self._store = store
        self._project_root = project_root.expanduser().resolve()
        self._profiles = {profile.profile_id: profile for profile in profiles}
        if len(self._profiles) != len(profiles):
            raise ControlledUpdateError("Verifier profile IDs must be unique")

    def evaluate(
        self,
        *,
        task_id: str,
        candidate_id: str,
        hidden_input: Path,
        hidden_reference: Path,
    ) -> dict[str, object]:
        proposal = self._store.load_proposal(
            task_id=task_id,
            candidate_id=candidate_id,
        )
        attempt_number = self._store.next_attempt_number(
            task_id=task_id,
            candidate_id=candidate_id,
        )
        if attempt_number > proposal.max_attempts:
            raise ControlledUpdateError("Candidate evaluation attempt budget is exhausted")
        profile = self._profiles.get(proposal.verifier_profile_id)
        if profile is None:
            raise ControlledUpdateError("Candidate verifier profile is not allow-listed")
        if proposal.verifier_profile_sha256 is None:
            raise ControlledUpdateError(
                "Legacy proposal lacks a pinned verifier profile hash"
            )
        observed_profile_sha = profile.contract_sha256(
            project_root=self._project_root
        )
        if observed_profile_sha != proposal.verifier_profile_sha256:
            raise ControlledUpdateError(
                "Verifier profile code differs from the pinned proposal"
            )
        proposal_sha = self._store.proposal_sha256(
            task_id=task_id,
            candidate_id=candidate_id,
        )
        attempt_id = "attempt_" + hashlib.sha256(
            f"{candidate_id}|{attempt_number}|{proposal_sha}".encode()
        ).hexdigest()[:16]
        attempt_directory = self._store.attempt_directory(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        registry_before = _directory_sha256(
            self._project_root / "registry" / "capabilities"
        )
        started = datetime.now(UTC).isoformat()
        try:
            execution = profile.run(
                proposal=proposal,
                attempt_directory=attempt_directory,
                project_root=self._project_root,
                runs_root=self._store.runs_root,
                hidden_input=hidden_input.expanduser().resolve(),
                hidden_reference=hidden_reference.expanduser().resolve(),
            )
        except Exception as error:  # noqa: BLE001 - profile is an isolated plugin boundary
            attempt_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            error_path = attempt_directory / "evaluation_error.txt"
            error_path.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            execution = ProfileExecution(
                package_lock_path=None,
                candidate_distribution_path=None,
                verifier_results=(
                    VerifierResult(
                        verifier_id="profile_execution",
                        visibility=VerifierVisibility.PUBLIC,
                        status=VerifierStatus.ERROR,
                        summary="Verifier profile could not complete.",
                        output_sha256=sha256_file(error_path),
                        metrics={"error_type": type(error).__name__},
                    ),
                ),
                unresolved_risks=("Verifier execution failed; candidate remains blocked.",),
            )
        registry_after = _directory_sha256(
            self._project_root / "registry" / "capabilities"
        )
        registry_unchanged = registry_before == registry_after
        security_payload = canonical_json_bytes(
            {
                "before": registry_before,
                "after": registry_after,
                "unchanged": registry_unchanged,
            }
        )
        security_result = VerifierResult(
            verifier_id="production_registry_unchanged",
            visibility=VerifierVisibility.SECURITY,
            status=(
                VerifierStatus.PASS if registry_unchanged else VerifierStatus.FAIL
            ),
            summary=(
                "Production Capability Registry was unchanged."
                if registry_unchanged
                else "Production Capability Registry changed during candidate evaluation."
            ),
            output_sha256=hashlib.sha256(security_payload).hexdigest(),
            metrics={"unchanged": registry_unchanged},
        )
        results = (*execution.verifier_results, security_result)
        all_pass = bool(results) and all(
            result.status is VerifierStatus.PASS for result in results
        )
        status = (
            CandidateStatus.PROMOTION_PENDING if all_pass else CandidateStatus.BLOCKED
        )
        evaluation = CandidateEvaluation(
            schema_version="1.0.0",
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            proposal_sha256=proposal_sha,
            started_at_utc=started,
            completed_at_utc=datetime.now(UTC).isoformat(),
            isolated_environment=True,
            package_lock=_artifact_reference(
                execution.package_lock_path,
                self._store.runs_root,
            ),
            candidate_distribution=_artifact_reference(
                execution.candidate_distribution_path,
                self._store.runs_root,
            ),
            verifier_results=results,
            production_registry_sha256_before=registry_before,
            production_registry_sha256_after=registry_after,
            status=status,
            can_request_human_decision=all_pass,
            can_write_production_registry=False,
            unresolved_risks=execution.unresolved_risks,
        )
        return self._store.persist_evaluation(evaluation)


class CandidateReviewService:
    """Build a read-only comparison packet for the human decision maker."""

    def __init__(
        self,
        *,
        store: CandidateUpdateStore,
        project_root: Path,
    ) -> None:
        self._store = store
        self._project_root = project_root.expanduser().resolve()

    def prepare(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
    ) -> dict[str, object]:
        proposal = self._store.load_proposal(
            task_id=task_id,
            candidate_id=candidate_id,
        )
        evaluation = self._store.load_evaluation(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        proposal_sha = self._store.proposal_sha256(
            task_id=task_id,
            candidate_id=candidate_id,
        )
        evaluation_sha = self._store.evaluation_sha256(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        if evaluation.proposal_sha256 != proposal_sha:
            raise ControlledUpdateError("Evaluation does not match the proposal")
        descriptor_path = self._find_target_descriptor(proposal)
        descriptor_reference = ArtifactReference(
            relative_path=descriptor_path.relative_to(self._project_root).as_posix(),
            sha256=sha256_file(descriptor_path),
        )
        dependencies = self._load_candidate_dependencies(evaluation, proposal)
        verifier_summary = tuple(
            {
                "verifier_id": result.verifier_id,
                "visibility": result.visibility.value,
                "status": result.status.value,
                "summary": result.summary,
            }
            for result in evaluation.verifier_results
        )
        recommendation = (
            "CONSIDER_OPTIONAL_VERIFIER_ONLY"
            if evaluation.status is CandidateStatus.PROMOTION_PENDING
            else "DO_NOT_PROMOTE"
        )
        review_id = "review_" + hashlib.sha256(
            (
                f"candidate_review_v1.1|{candidate_id}|{attempt_id}|"
                f"{proposal_sha}|{evaluation_sha}"
            ).encode()
        ).hexdigest()[:16]
        review = CandidateReview(
            schema_version="1.1.0",
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
            review_id=review_id,
            created_at_utc=datetime.now(UTC).isoformat(),
            proposal_sha256=proposal_sha,
            evaluation_sha256=evaluation_sha,
            target_descriptor=descriptor_reference,
            verifier_summary=verifier_summary,
            resolved_candidate_dependencies=dependencies,
            unresolved_risks=evaluation.unresolved_risks,
            recommendation=recommendation,
            required_human_checks=(
                "Confirm the declared license and compatibility with the project license.",
                "Decide whether the cross-implementation reliability benefit justifies the added dependency stack.",
                "Keep R survival as the primary implementation unless a separate scientific validation changes that decision.",
                "If approved, authorize a separate reviewed Registry and workflow change; do not mutate the existing descriptor.",
            ),
            can_enter_human_decision=True,
            can_write_production_registry=False,
        )
        return self._store.persist_review(review)

    def _find_target_descriptor(self, proposal: CandidateProposal) -> Path:
        registry_directory = self._project_root / "registry" / "capabilities"
        matches: list[Path] = []
        for path in registry_directory.glob("*.json"):
            if path.name == "classes.json":
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ControlledUpdateError(
                    f"Cannot inspect production descriptor: {path}"
                ) from error
            if (
                isinstance(payload, dict)
                and payload.get("capability_id") == proposal.target_capability_id
                and payload.get("version") == proposal.current_capability_version
            ):
                matches.append(path)
        if len(matches) != 1:
            raise ControlledUpdateError(
                "Target production Capability descriptor is absent or duplicated"
            )
        return matches[0]

    def _load_candidate_dependencies(
        self,
        evaluation: CandidateEvaluation,
        proposal: CandidateProposal,
    ) -> tuple[str, ...]:
        if evaluation.package_lock is None:
            return ()
        path = (self._store.runs_root / evaluation.package_lock.relative_path).resolve()
        try:
            path.relative_to(self._store.runs_root)
        except ValueError as error:
            raise ControlledUpdateError("Package lock path escapes runs root") from error
        if sha256_file(path) != evaluation.package_lock.sha256:
            raise ControlledUpdateError("Package lock failed integrity validation")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise ControlledUpdateError("Cannot read candidate package lock") from error
        normalized: list[str] = []
        direct_prefix = f"{proposal.package_name} @ file://"
        for line in lines:
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            if value.startswith(direct_prefix):
                value = (
                    f"{proposal.package_name}=={proposal.package_version} "
                    f"--wheel-sha256={proposal.distribution_sha256}"
                )
            normalized.append(value)
        return tuple(sorted(normalized))


class PromotionDecisionService:
    """Record a human decision; never modify the production Registry itself."""

    def __init__(self, *, store: CandidateUpdateStore) -> None:
        self._store = store

    def record(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
        review_id: str,
        decided_by: str,
        decision: HumanDecision,
        justification: str,
    ) -> dict[str, object]:
        if not decided_by.strip() or not justification.strip():
            raise ControlledUpdateError(
                "Human decision requires actor and substantive justification"
            )
        evaluation = self._store.load_evaluation(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        review = self._store.load_review(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
            review_id=review_id,
        )
        evaluation_sha = self._store.evaluation_sha256(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        if (
            review.evaluation_sha256 != evaluation_sha
            or not review.can_enter_human_decision
        ):
            raise ControlledUpdateError(
                "Human decision requires the exact eligible review packet"
            )
        if (
            decision is HumanDecision.APPROVE
            and (
                evaluation.status is not CandidateStatus.PROMOTION_PENDING
                or not evaluation.can_request_human_decision
            )
        ):
            raise ControlledUpdateError(
                "A blocked or incomplete evaluation cannot be approved"
            )
        status = (
            CandidateStatus.APPROVED
            if decision is HumanDecision.APPROVE
            else CandidateStatus.REJECTED
        )
        record = PromotionDecision(
            schema_version="1.0.0",
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
            evaluation_sha256=evaluation_sha,
            review_id=review.review_id,
            review_sha256=self._store.review_sha256(
                task_id=task_id,
                candidate_id=candidate_id,
                attempt_id=attempt_id,
                review_id=review.review_id,
            ),
            decided_at_utc=datetime.now(UTC).isoformat(),
            decided_by=decided_by.strip(),
            decision=decision,
            justification=justification.strip(),
            status=status,
            authorizes_registry_change=(decision is HumanDecision.APPROVE),
            registry_change_completed=False,
        )
        return self._store.persist_decision(record)


def _artifact_reference(
    path: Path | None,
    runs_root: Path,
) -> ArtifactReference | None:
    if path is None:
        return None
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(runs_root)
    except ValueError as error:
        raise CandidateUpdateStoreError("Evaluation Artifact escapes runs root") from error
    return ArtifactReference(
        relative_path=relative.as_posix(),
        sha256=sha256_file(resolved),
    )


def _directory_sha256(directory: Path) -> str:
    if not directory.is_dir():
        raise ControlledUpdateError(f"Registry directory is missing: {directory}")
    digest = hashlib.sha256()
    for path in sorted(item for item in directory.rglob("*") if item.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _require_https(url: str, expected_host: str | None = None) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ControlledUpdateError("Candidate URLs must use HTTPS")
    if expected_host is not None and parsed.hostname != expected_host:
        raise ControlledUpdateError(f"Candidate URL must use {expected_host}")
