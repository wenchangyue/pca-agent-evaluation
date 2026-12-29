"""Typed records shared by controlled analysis workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class AnalysisStageStatus(StrEnum):
    SCIENTIFIC_REVIEW_REQUIRED = "SCIENTIFIC_REVIEW_REQUIRED"
    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"
    REVISION_REQUIRED = "REVISION_REQUIRED"
    FAILED = "FAILED"


class ValidationSeverity(StrEnum):
    PASS = "PASS"
    WARNING = "WARNING"
    ERROR = "ERROR"


class ReviewVerdict(StrEnum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAIL = "FAIL"


@dataclass(frozen=True, slots=True)
class AnalysisArtifactReference:
    artifact_type: str
    relative_path: str
    sha256: str
    byte_size: int
    media_type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AnalysisValidationResult:
    validation_id: str
    severity: ValidationSeverity
    message: str
    observed: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["severity"] = self.severity.value
        return payload


@dataclass(frozen=True, slots=True)
class CommandExecutionRecord:
    command_id: str
    argv: tuple[str, ...]
    working_directory_relative_path: str
    started_at_utc: str
    completed_at_utc: str
    exit_code: int
    executable_version: str
    script_sha256: str
    stdout_artifact: AnalysisArtifactReference
    stderr_artifact: AnalysisArtifactReference

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["argv"] = list(self.argv)
        payload["stdout_artifact"] = self.stdout_artifact.to_dict()
        payload["stderr_artifact"] = self.stderr_artifact.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class ModelProvenance:
    provider: str
    model: str
    host: str
    prompt_version: str
    role: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
