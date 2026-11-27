"""Immutable storage for candidate proposals, evaluations and human decisions."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pca_research_agent.evidence.artifacts import TASK_ID_PATTERN
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.updates.models import (
    CandidateEvaluation,
    CandidateProposal,
    CandidateReview,
    PromotionDecision,
)

CANDIDATE_ID_PATTERN = re.compile(r"^candidate_[0-9a-f]{16}$")
ATTEMPT_ID_PATTERN = re.compile(r"^attempt_[0-9a-f]{16}$")
REVIEW_ID_PATTERN = re.compile(r"^review_[0-9a-f]{16}$")


class CandidateUpdateStoreError(RuntimeError):
    """Raised when an update Artifact is missing, duplicated or changed."""


class CandidateUpdateStore:
    def __init__(self, runs_root: Path) -> None:
        self._runs_root = runs_root.expanduser().resolve()

    @property
    def runs_root(self) -> Path:
        return self._runs_root

    def persist_proposal(self, proposal: CandidateProposal) -> dict[str, Any]:
        self._validate_candidate(proposal.task_id, proposal.candidate_id)
        directory = self._candidate_directory(proposal.task_id, proposal.candidate_id)
        path = directory / "proposal.json"
        content = canonical_json_bytes(proposal.to_dict())
        _write_private(path, content)
        reference = _reference(path, self._runs_root)
        _write_private(
            directory / "proposal_artifact_index.json",
            canonical_json_bytes(
                {
                    "schema_version": "1.0.0",
                    "task_id": proposal.task_id,
                    "candidate_id": proposal.candidate_id,
                    "proposal": reference,
                }
            ),
        )
        return {"proposal": proposal.to_dict(), "artifact": reference}

    def load_proposal(self, *, task_id: str, candidate_id: str) -> CandidateProposal:
        self._validate_candidate(task_id, candidate_id)
        directory = self._candidate_directory(task_id, candidate_id)
        path = directory / "proposal.json"
        index_path = directory / "proposal_artifact_index.json"
        payload = _load_json_object(path)
        index = _load_json_object(index_path)
        _verify_reference(
            index.get("proposal"),
            path=path,
            runs_root=self._runs_root,
        )
        proposal = CandidateProposal.from_dict(payload)
        if proposal.task_id != task_id or proposal.candidate_id != candidate_id:
            raise CandidateUpdateStoreError("Candidate proposal identity mismatch")
        return proposal

    def next_attempt_number(self, *, task_id: str, candidate_id: str) -> int:
        directory = self._candidate_directory(task_id, candidate_id) / "attempts"
        if not directory.exists():
            return 1
        attempts = [
            path
            for path in directory.iterdir()
            if path.is_dir() and ATTEMPT_ID_PATTERN.fullmatch(path.name)
        ]
        return len(attempts) + 1

    def attempt_directory(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
    ) -> Path:
        self._validate_candidate(task_id, candidate_id)
        if not ATTEMPT_ID_PATTERN.fullmatch(attempt_id):
            raise CandidateUpdateStoreError("Invalid attempt_id")
        directory = (
            self._candidate_directory(task_id, candidate_id) / "attempts" / attempt_id
        ).resolve()
        self._require_within_root(directory)
        return directory

    def persist_evaluation(self, evaluation: CandidateEvaluation) -> dict[str, Any]:
        directory = self.attempt_directory(
            task_id=evaluation.task_id,
            candidate_id=evaluation.candidate_id,
            attempt_id=evaluation.attempt_id,
        )
        path = directory / "evaluation.json"
        content = canonical_json_bytes(evaluation.to_dict())
        _write_private(path, content)
        reference = _reference(path, self._runs_root)
        _write_private(
            directory / "evaluation_artifact_index.json",
            canonical_json_bytes(
                {
                    "schema_version": "1.0.0",
                    "task_id": evaluation.task_id,
                    "candidate_id": evaluation.candidate_id,
                    "attempt_id": evaluation.attempt_id,
                    "evaluation": reference,
                }
            ),
        )
        return {"evaluation": evaluation.to_dict(), "artifact": reference}

    def load_evaluation(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
    ) -> CandidateEvaluation:
        directory = self.attempt_directory(
            task_id=task_id,
            candidate_id=candidate_id,
            attempt_id=attempt_id,
        )
        path = directory / "evaluation.json"
        index = _load_json_object(directory / "evaluation_artifact_index.json")
        _verify_reference(
            index.get("evaluation"),
            path=path,
            runs_root=self._runs_root,
        )
        evaluation = CandidateEvaluation.from_dict(_load_json_object(path))
        if (
            evaluation.task_id != task_id
            or evaluation.candidate_id != candidate_id
            or evaluation.attempt_id != attempt_id
        ):
            raise CandidateUpdateStoreError("Candidate evaluation identity mismatch")
        return evaluation

    def persist_decision(self, decision: PromotionDecision) -> dict[str, Any]:
        directory = self._candidate_directory(
            decision.task_id,
            decision.candidate_id,
        )
        path = directory / "promotion_decision.json"
        content = canonical_json_bytes(decision.to_dict())
        _write_private(path, content)
        return {
            "decision": decision.to_dict(),
            "artifact": _reference(path, self._runs_root),
        }

    def persist_review(self, review: CandidateReview) -> dict[str, Any]:
        if not REVIEW_ID_PATTERN.fullmatch(review.review_id):
            raise CandidateUpdateStoreError("Invalid review_id")
        attempt_directory = self.attempt_directory(
            task_id=review.task_id,
            candidate_id=review.candidate_id,
            attempt_id=review.attempt_id,
        )
        directory = attempt_directory / "review"
        path = directory / f"{review.review_id}.json"
        content = canonical_json_bytes(review.to_dict())
        _write_private(path, content)
        reference = _reference(path, self._runs_root)
        _write_private(
            directory / f"{review.review_id}.artifact_index.json",
            canonical_json_bytes(
                {
                    "schema_version": "1.0.0",
                    "task_id": review.task_id,
                    "candidate_id": review.candidate_id,
                    "attempt_id": review.attempt_id,
                    "review_id": review.review_id,
                    "review": reference,
                }
            ),
        )
        return {"review": review.to_dict(), "artifact": reference}

    def load_review(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
        review_id: str,
    ) -> CandidateReview:
        if not REVIEW_ID_PATTERN.fullmatch(review_id):
            raise CandidateUpdateStoreError("Invalid review_id")
        directory = (
            self.attempt_directory(
                task_id=task_id,
                candidate_id=candidate_id,
                attempt_id=attempt_id,
            )
            / "review"
        )
        path = directory / f"{review_id}.json"
        index_path = directory / f"{review_id}.artifact_index.json"
        if not index_path.exists():
            legacy_path = directory / "review_artifact_index.json"
            index_path = legacy_path
        index = _load_json_object(index_path)
        _verify_reference(
            index.get("review"),
            path=path,
            runs_root=self._runs_root,
        )
        review = CandidateReview.from_dict(_load_json_object(path))
        if (
            review.task_id != task_id
            or review.candidate_id != candidate_id
            or review.attempt_id != attempt_id
            or review.review_id != review_id
        ):
            raise CandidateUpdateStoreError("Candidate review identity mismatch")
        return review

    def proposal_sha256(self, *, task_id: str, candidate_id: str) -> str:
        path = self._candidate_directory(task_id, candidate_id) / "proposal.json"
        return sha256_file(path)

    def evaluation_sha256(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
    ) -> str:
        path = (
            self.attempt_directory(
                task_id=task_id,
                candidate_id=candidate_id,
                attempt_id=attempt_id,
            )
            / "evaluation.json"
        )
        return sha256_file(path)

    def review_sha256(
        self,
        *,
        task_id: str,
        candidate_id: str,
        attempt_id: str,
        review_id: str,
    ) -> str:
        path = (
            self.attempt_directory(
                task_id=task_id,
                candidate_id=candidate_id,
                attempt_id=attempt_id,
            )
            / "review"
            / f"{review_id}.json"
        )
        return sha256_file(path)

    def _candidate_directory(self, task_id: str, candidate_id: str) -> Path:
        directory = (
            self._runs_root
            / task_id
            / "capability_updates"
            / candidate_id
        ).resolve()
        self._require_within_root(directory)
        return directory

    def _validate_candidate(self, task_id: str, candidate_id: str) -> None:
        if (
            not TASK_ID_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
        ):
            raise CandidateUpdateStoreError("Invalid task_id")
        if not CANDIDATE_ID_PATTERN.fullmatch(candidate_id):
            raise CandidateUpdateStoreError("Invalid candidate_id")

    def _require_within_root(self, path: Path) -> None:
        try:
            path.relative_to(self._runs_root)
        except ValueError as error:
            raise CandidateUpdateStoreError("Candidate path escapes runs root") from error


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise CandidateUpdateStoreError(f"Cannot hash Artifact: {path}") from error
    return digest.hexdigest()


def _reference(path: Path, runs_root: Path) -> dict[str, Any]:
    return {
        "relative_path": path.relative_to(runs_root).as_posix(),
        "sha256": sha256_file(path),
        "byte_size": path.stat().st_size,
        "media_type": "application/json",
    }


def _verify_reference(reference: object, *, path: Path, runs_root: Path) -> None:
    if not isinstance(reference, dict):
        raise CandidateUpdateStoreError("Artifact reference is invalid")
    if (
        reference.get("relative_path") != path.relative_to(runs_root).as_posix()
        or reference.get("sha256") != sha256_file(path)
        or reference.get("byte_size") != path.stat().st_size
    ):
        raise CandidateUpdateStoreError("Candidate Artifact failed integrity check")


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CandidateUpdateStoreError(f"Cannot load Candidate Artifact: {path}") from error
    if not isinstance(payload, dict):
        raise CandidateUpdateStoreError("Candidate Artifact must be a JSON object")
    return payload


def _write_private(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        write_private(path, content)
    except FileExistsError as error:
        raise CandidateUpdateStoreError(f"Candidate Artifact already exists: {path}") from error
