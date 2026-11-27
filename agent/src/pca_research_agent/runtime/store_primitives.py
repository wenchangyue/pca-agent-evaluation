"""Shared low-level primitives for private, append-only project Stores."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import stat
import time
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

SENSITIVE_FIELD_NAMES_V1 = (
    "api_key",
    "apikey",
    "authorization",
    "email",
    "ncbi_api_key",
    "ncbi_email",
    "secret",
    "token",
)


def canonical_json_bytes(
    payload: Mapping[str, Any],
    *,
    error_type: type[Exception],
    error_message: str,
) -> bytes:
    """Return canonical JSON bytes with the project's terminal newline."""

    try:
        return (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
    except (RecursionError, TypeError, ValueError) as error:
        raise error_type(error_message) from error


def artifact_reference(
    *,
    artifact_type: str,
    relative_path: str,
    content: bytes,
) -> dict[str, Any]:
    """Build the common immutable JSON Artifact reference."""

    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def reject_sensitive_json_fields(
    content: bytes,
    *,
    error_type: type[Exception],
    invalid_json_message: str,
    sensitive_field_message: str,
    nesting_message: str,
) -> None:
    """Reject project-wide credential field names at any JSON depth."""

    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise error_type(invalid_json_message) from error

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower().replace("-", "_") in SENSITIVE_FIELD_NAMES_V1:
                    raise error_type(sensitive_field_message)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    try:
        visit(payload)
    except RecursionError as error:
        raise error_type(nesting_message) from error


def write_private(path: Path, content: bytes, *, cleanup_on_error: bool = False) -> None:
    """Create one private file durably without overwriting an existing path."""

    descriptor = os.open(
        path,
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    created = None
    try:
        created = os.fstat(descriptor)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb", closefd=True) as handle:
            descriptor = -1  # The stream now owns and closes the descriptor.
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        if cleanup_on_error and created is not None:
            try:
                current = path.lstat()
                if (current.st_dev, current.st_ino) == (created.st_dev, created.st_ino):
                    path.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def fsync_directory(path: Path) -> None:
    """Synchronize directory metadata after an immutable rename or create."""

    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def ensure_private_directory_chain(
    root: Path,
    target: Path,
    *,
    error_type: type[Exception],
    invalid_directory_message: str,
    create: bool,
) -> None:
    """Create or verify private directories without following a path symlink."""

    trusted_root = root.expanduser().resolve()
    candidate = target.expanduser()
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).absolute()
    try:
        relative = candidate.relative_to(trusted_root)
    except ValueError as error:
        raise error_type(invalid_directory_message) from error
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise error_type(invalid_directory_message)
    current = trusted_root
    for component in relative.parts:
        current = current / component
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            if not create:
                raise error_type(invalid_directory_message) from None
            try:
                current.mkdir(mode=0o700)
            except FileExistsError:
                pass
            except OSError as error:
                raise error_type(invalid_directory_message) from error
            try:
                metadata = current.lstat()
            except OSError as error:
                raise error_type(invalid_directory_message) from error
        except OSError as error:
            raise error_type(invalid_directory_message) from error
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISDIR(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise error_type(invalid_directory_message)


class FileLock:
    """Private regular-file lock supporting exclusive writers and shared readers."""

    def __init__(
        self,
        path: Path,
        *,
        error_type: type[Exception],
        invalid_lock_message: str,
        create: bool = True,
        shared: bool = False,
        blocking: bool = True,
        timeout_seconds: float | None = None,
        unavailable_lock_message: str | None = None,
    ) -> None:
        self._path = path
        self._error_type = error_type
        self._invalid_lock_message = invalid_lock_message
        self._create = create
        self._shared = shared
        self._blocking = blocking
        self._timeout_seconds = timeout_seconds
        self._unavailable_lock_message = unavailable_lock_message or invalid_lock_message
        self._handle: BinaryIO | None = None
        if timeout_seconds is not None and timeout_seconds < 0:
            raise ValueError("timeout_seconds cannot be negative")

    def __enter__(self) -> Self:
        descriptor: int | None = None
        created = False
        try:
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            if self._create:
                try:
                    descriptor = os.open(
                        self._path,
                        os.O_RDWR | os.O_CREAT | os.O_EXCL | nofollow,
                        0o600,
                    )
                    created = True
                except FileExistsError:
                    descriptor = os.open(
                        self._path,
                        os.O_RDWR | nofollow,
                    )
            else:
                descriptor = os.open(
                    self._path,
                    os.O_RDWR | nofollow,
                )
            if created:
                os.fchmod(descriptor, 0o600)
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) & 0o077
            ):
                raise self._error_type(self._invalid_lock_message)
            self._handle = os.fdopen(descriptor, "r+b", closefd=True)
            descriptor = None
            operation = fcntl.LOCK_SH if self._shared else fcntl.LOCK_EX
            if self._blocking and self._timeout_seconds is None:
                fcntl.flock(self._handle.fileno(), operation)
            else:
                deadline = (
                    time.monotonic() + self._timeout_seconds
                    if self._timeout_seconds is not None
                    else None
                )
                while True:
                    try:
                        fcntl.flock(self._handle.fileno(), operation | fcntl.LOCK_NB)
                        break
                    except BlockingIOError as error:
                        if not self._blocking or (
                            deadline is not None and time.monotonic() >= deadline
                        ):
                            raise self._error_type(
                                self._unavailable_lock_message
                            ) from error
                        time.sleep(0.01)
        except BaseException:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            if descriptor is not None:
                os.close(descriptor)
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None
