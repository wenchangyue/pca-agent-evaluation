"""Non-authoritative copies of verified post-decision Coordinator projections.

Only the decision action writes these files. Inspection never creates them and
no runtime loader uses them to grant permissions or to admit scientific content.
The control log and its source-bound child artifacts remain authoritative.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any

from pca_research_agent.runtime.store_primitives import (
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)


def persist_decision_snapshot(root: Path, snapshot: dict[str, Any]) -> Path:
    """Persist an exact projection supplied by the verified decision action."""
    statuses = {
        "ACCEPT": "CLAIM_DIRECTION_RESULT_ACCEPTED",
        "ACCEPT_NO_ELIGIBLE_OUTPUT": "CLAIM_DIRECTION_RESULT_ACCEPTED_NO_ELIGIBLE_OUTPUT",
        "REJECT": "CLAIM_DIRECTION_RESULT_REJECTED",
    }
    delegated = snapshot.get("delegated_state") or {}
    decision = delegated.get("researcher_decision") or {}
    task_id = snapshot.get("task_id")
    if (
        not isinstance(task_id, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", task_id)
        or decision.get("action") not in statuses
        or snapshot.get("status") != statuses.get(decision.get("action"), "INVALID")
        or snapshot.get("phase") != "RESEARCHER_DECISION"
        or snapshot.get("next_action") != "NONE"
        or snapshot.get("automatic_action_allowed") is not False
        or not snapshot.get("permissions")
        or any(value is not False for value in snapshot["permissions"].values())
        or delegated.get("can_enter_claim_ledger") is not False
        or delegated.get("truth_assessed") is not False
        or delegated.get("claim_direction_executed") is not True
    ):
        raise ValueError("Snapshot requires a closed post-Claim Direction decision projection")
    content = canonical_json_bytes(
        snapshot, error_type=ValueError, error_message="Invalid decision snapshot",
    )
    reject_sensitive_json_fields(
        content, error_type=ValueError,
        invalid_json_message="Invalid decision snapshot JSON",
        sensitive_field_message="Decision snapshot contains credential-like fields",
        nesting_message="Decision snapshot exceeds nesting limit",
    )
    directory = root / task_id / "coordinator" / "claim_direction_decision_snapshots"
    ensure_private_directory_chain(
        root, directory, create=True, error_type=ValueError,
        invalid_directory_message="Unsafe decision snapshot directory",
    )
    path = directory / f"{hashlib.sha256(content).hexdigest()}.json"
    try:
        write_private(path, content, cleanup_on_error=True)
        fsync_directory(directory)
    except FileExistsError:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            metadata = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) & 0o077
                or handle.read() != content
            ):
                raise ValueError("Decision snapshot bytes or file safety drifted")
    return path
