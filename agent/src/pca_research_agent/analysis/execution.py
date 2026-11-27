"""Execute registered local scripts without a shell and preserve their outputs."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


class AnalysisExecutionError(RuntimeError):
    """Raised when a controlled analysis command fails."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    argv: tuple[str, ...]
    started_at_utc: str
    completed_at_utc: str
    exit_code: int
    stdout: bytes
    stderr: bytes


class CommandExecutor:
    def __init__(self, *, timeout_seconds: float = 180.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._timeout_seconds = timeout_seconds

    def run(self, argv: tuple[str, ...], *, cwd: Path) -> CommandResult:
        if not argv or any(not item for item in argv):
            raise ValueError("argv must contain non-empty arguments")
        started = datetime.now(UTC).isoformat()
        try:
            completed = subprocess.run(
                argv,
                cwd=cwd,
                check=False,
                capture_output=True,
                timeout=self._timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise AnalysisExecutionError(f"Analysis command could not complete: {error}") from error
        result = CommandResult(
            argv=argv,
            started_at_utc=started,
            completed_at_utc=datetime.now(UTC).isoformat(),
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        if result.exit_code != 0:
            tail = result.stderr.decode("utf-8", errors="replace")[-1000:]
            raise AnalysisExecutionError(f"Analysis command exited with {result.exit_code}: {tail}")
        return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
