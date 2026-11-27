"""Closed-authority scientific review gate for Evidence-aware Plan candidates.

The workflow has three distinct stages: a structured scientific proposal, a
deterministic check, and an independent scientific review.  Every stage is
rebuilt from the current EvidenceAwarePlanCandidate request.  Only the final
four-Artifact review bundle is persisted; no ResearchPlanGraph, WorkNode event,
completion, analysis attempt, or dependent release is created here.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import SENSITIVE_FIELD_NAMES
from pca_research_agent.planning.evidence_completion_import import (
    EvidenceCompletionImportCheckError,
    _artifact_reference,
    _assert_no_symlink_components,
    _canonical_json_bytes,
    _CheckFileLock,
    _fsync_directory,
    _mkdir_private_if_missing,
    _read_canonical_private_json,
    _scan_sensitive_content_for_write,
    _sha256,
    _write_private,
)
from pca_research_agent.planning.evidence_plan_candidate import (
    EvidenceAwarePlanCandidateCompiler,
    EvidenceAwarePlanCandidateError,
    EvidenceAwarePlanCandidateRequest,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

REVIEW_DIMENSIONS = (
    "QUESTION_AND_CLAIM_ALIGNMENT",
    "EVIDENCE_STAGE_SEMANTICS",
    "DEPENDENCY_AND_ORDERING_INTEGRITY",
    "CAPABILITY_AND_REGISTRY_BINDING",
    "PROVENANCE_AND_CURRENTNESS",
    "COMPLETION_IMPORT_AND_DECISION_BINDING",
    "AUTHORITY_AND_MATERIALIZATION_BOUNDARY",
    "LIMITATION_AND_CLAIM_TRUTH_VISIBILITY",
)

DETERMINISTIC_CHECKS = (
    "CURRENT_CANDIDATE_RECOMPILED",
    "CANDIDATE_IDENTITY_MATCHES",
    "CANDIDATE_SCHEMA_VALID",
    "ALL_FIVE_NODES_REVIEW_READY",
    "DEPENDENCY_CHAIN_RESOLVED",
    "EXACT_DECISIONS_CURRENT_AND_APPROVED",
    "REGISTRY_BINDING_CURRENT",
    "ALL_REVIEW_DIMENSIONS_PRESENT",
    "AFFECTED_WORK_NODE_IDS_VALID",
    "AUTHORITY_REMAINS_CLOSED",
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CANDIDATE_ID = re.compile(r"^evidence_plan_candidate_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVIEW_ID = re.compile(r"^evidence_plan_scientific_review_[0-9a-f]{20}$")
_ALLOWED_MODES = {
    "CODEX_HOST",
    "CLAUDE_CODE_HOST",
    "PROVIDER_API",
    "OTHER_HOST",
}
_ALLOWED_VERDICTS = {"PASS", "REVISE", "BLOCK"}
_ALLOWED_OVERALL = {"APPROVE", "REVISE", "BLOCK"}
_CREDENTIAL_VALUE_VARIABLES = {
    "NCBI_EMAIL",
    "NCBI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
}
_FILENAMES = {
    "packet": "evidence_plan_scientific_review_packet.json",
    "proposal": "evidence_plan_scientific_review_proposal.json",
    "check": "evidence_plan_scientific_review_check.json",
    "review": "evidence_plan_scientific_review.json",
    "index": "artifact_index.json",
}
_EXPECTED_FILENAMES = frozenset(_FILENAMES.values())
_ARTIFACT_TYPES = {
    "packet": "evidence_plan_scientific_review_packet",
    "proposal": "evidence_plan_scientific_review_proposal",
    "check": "evidence_plan_scientific_review_check",
    "review": "evidence_plan_scientific_review",
}


class EvidencePlanScientificReviewError(RuntimeError):
    """Raised when a Plan scientific review cannot be trusted."""


def evidence_plan_review_closed_authority() -> dict[str, bool]:
    """Return the authority envelope shared by packet, proposal, and check."""

    return {
        "can_persist_plan": False,
        "can_execute": False,
        "can_create_analysis_attempt": False,
        "can_materialize_work_node_completion": False,
        "can_append_work_node_event": False,
        "can_release_dependents": False,
        "can_write_research_task_completion": False,
        "can_start_coordinator": False,
        "scientific_claim_truth_assessed": False,
    }


def evidence_plan_review_final_authority() -> dict[str, bool]:
    """Keep researcher approval and all downstream authority closed in v0."""

    return {
        "can_request_researcher_plan_approval": False,
        **evidence_plan_review_closed_authority(),
    }


class EvidencePlanScientificReviewWorkflow:
    """Prepare, check, independently review, and persist one exact candidate."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        now: Any | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._registry = capability_registry or CapabilityRegistry()
        self._compiler = EvidenceAwarePlanCandidateCompiler(
            self._root,
            capability_registry=self._registry,
        )
        self._schema_root = resource_root() / "schemas"
        self._validators = {
            name: _load_validator(self._schema_root / filename)
            for name, filename in {
                "candidate": "evidence_aware_plan_candidate.schema.json",
                "packet": "evidence_plan_scientific_review_packet.schema.json",
                "proposal": "evidence_plan_scientific_review_proposal.schema.json",
                "check": "evidence_plan_scientific_review_check.schema.json",
                "review": "evidence_plan_scientific_review.schema.json",
                "index": (
                    "evidence_plan_scientific_review_artifact_index.schema.json"
                ),
            }.items()
        }
        self._now = now or (lambda: datetime.now(UTC))

    def prepare(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
    ) -> dict[str, Any]:
        """Return a bounded proposal request without writing to the run tree."""

        packet = self._current_packet(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
        )
        return {
            "status": "PLAN_SCIENTIFIC_REVIEW_PROPOSAL_REQUIRED",
            "review_packet": packet,
            "model_request": _proposal_model_request(packet),
        }

    def check_proposal(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        proposal_submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Validate a proposal and derive its deterministic PASS check."""

        packet = self._current_packet(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
        )
        proposal = self._proposal_from_submission(packet, proposal_submission)
        check = self._deterministic_check(packet, proposal)
        return {
            "status": "PLAN_SCIENTIFIC_REVIEW_REQUIRED",
            "review_packet": packet,
            "scientific_review_proposal": proposal,
            "deterministic_check": check,
            "model_request": _independent_review_model_request(
                packet,
                proposal,
                check,
            ),
        }

    def finalize_review(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        scientific_review_proposal: Mapping[str, Any],
        deterministic_check: Mapping[str, Any],
        review_submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist one immutable final review bundle for the exact candidate."""

        # Preflight performs all current-state and model-output checks before a lock
        # file or output directory can be created.
        packet, proposal, check, review = self._build_final_payloads(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            scientific_review_proposal=scientific_review_proposal,
            deterministic_check=deterministic_check,
            review_submission=review_submission,
        )
        task_id = request.evidence_lane.task_id
        with _CheckFileLock(self._lock_path(task_id)):
            # Repeat authoritative replay while holding the task-scoped lock.
            packet, proposal, check, review = self._build_final_payloads(
                request=request,
                evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
                candidate_sha256=candidate_sha256,
                scientific_review_proposal=scientific_review_proposal,
                deterministic_check=deterministic_check,
                review_submission=review_submission,
            )
            target = self._bundle(task_id, evidence_aware_plan_candidate_id)
            if target.exists():
                existing_review_id = self._existing_review_id(target)
                existing = self.load_current(
                    request=request,
                    evidence_aware_plan_candidate_id=(
                        evidence_aware_plan_candidate_id
                    ),
                    candidate_sha256=candidate_sha256,
                    evidence_plan_scientific_review_id=existing_review_id,
                )
                if existing["scientific_review"] != review:
                    raise EvidencePlanScientificReviewError(
                        "Exact Evidence Plan candidate already has a different "
                        "final scientific review"
                    )
                return existing

            payloads = {
                "packet": packet,
                "proposal": proposal,
                "check": check,
                "review": review,
            }
            contents = {
                name: _canonical_json_bytes(payload)
                for name, payload in payloads.items()
            }
            scanned: set[str] = set()
            try:
                for name, payload in payloads.items():
                    scanned.update(
                        _scan_sensitive_content_for_write(payload, contents[name])
                    )
            except EvidenceCompletionImportCheckError as error:
                raise EvidencePlanScientificReviewError(
                    "Evidence Plan review bundle contains sensitive content"
                ) from error

            references = [
                _artifact_reference(
                    root=self._root,
                    path=target / _FILENAMES[name],
                    artifact_type=_ARTIFACT_TYPES[name],
                    content=contents[name],
                )
                for name in ("packet", "proposal", "check", "review")
            ]
            review_id = str(review["evidence_plan_scientific_review_id"])
            created_at = _canonical_utc(self._now())
            index = {
                "schema_version": "0.1.0",
                "artifact_index_id": f"index_{review_id}",
                "task_id": task_id,
                "evidence_aware_plan_candidate_id": (
                    evidence_aware_plan_candidate_id
                ),
                "evidence_plan_review_packet_id": packet[
                    "evidence_plan_review_packet_id"
                ],
                "evidence_plan_review_proposal_id": proposal[
                    "evidence_plan_review_proposal_id"
                ],
                "evidence_plan_review_check_id": check[
                    "evidence_plan_review_check_id"
                ],
                "evidence_plan_scientific_review_id": review_id,
                "created_at_utc": created_at,
                "credential_scan": {
                    "status": "PASS",
                    "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
                    "configured_value_variables_scanned": sorted(scanned),
                },
                "files": references,
            }
            self._validate("index", index)
            index_content = _canonical_json_bytes(index)
            try:
                scanned.update(
                    _scan_sensitive_content_for_write(index, index_content)
                )
            except EvidenceCompletionImportCheckError as error:
                raise EvidencePlanScientificReviewError(
                    "Evidence Plan review Artifact index contains sensitive content"
                ) from error
            if index["credential_scan"]["configured_value_variables_scanned"] != sorted(
                scanned
            ):
                index["credential_scan"]["configured_value_variables_scanned"] = sorted(
                    scanned
                )
                self._validate("index", index)
                index_content = _canonical_json_bytes(index)
                try:
                    _scan_sensitive_content_for_write(index, index_content)
                except EvidenceCompletionImportCheckError as error:
                    raise EvidencePlanScientificReviewError(
                        "Evidence Plan review Artifact index contains sensitive content"
                    ) from error

            parent = target.parent
            try:
                _mkdir_private_if_missing(parent)
                staging = Path(
                    tempfile.mkdtemp(
                        prefix=f".{evidence_aware_plan_candidate_id}.",
                        dir=parent,
                    )
                )
                os.chmod(staging, 0o700)
                try:
                    for name in ("packet", "proposal", "check", "review"):
                        _write_private(staging / _FILENAMES[name], contents[name])
                    _write_private(staging / _FILENAMES["index"], index_content)
                    _fsync_directory(staging)
                    os.rename(staging, target)
                    _fsync_directory(parent)
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
            except (EvidenceCompletionImportCheckError, OSError) as error:
                if target.exists():
                    try:
                        existing = self.load_current(
                            request=request,
                            evidence_aware_plan_candidate_id=(
                                evidence_aware_plan_candidate_id
                            ),
                            candidate_sha256=candidate_sha256,
                            evidence_plan_scientific_review_id=review_id,
                        )
                    except EvidencePlanScientificReviewError:
                        pass
                    else:
                        if existing["scientific_review"] == review:
                            return existing
                raise EvidencePlanScientificReviewError(
                    "Cannot atomically persist Evidence Plan scientific review"
                ) from error

        return self.load_current(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=str(
                review["evidence_plan_scientific_review_id"]
            ),
        )

    def load_current(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
    ) -> dict[str, Any]:
        """Load and replay-verify a final review against current source state."""

        if not _REVIEW_ID.fullmatch(evidence_plan_scientific_review_id):
            raise EvidencePlanScientificReviewError(
                "Invalid Evidence Plan scientific review identity"
            )
        task_id = request.evidence_lane.task_id
        target = self._bundle(task_id, evidence_aware_plan_candidate_id)
        try:
            _assert_no_symlink_components(target, root=self._root)
            names = frozenset(path.name for path in target.iterdir())
        except (EvidenceCompletionImportCheckError, OSError) as error:
            raise EvidencePlanScientificReviewError(
                "Cannot enumerate Evidence Plan review bundle"
            ) from error
        if names != _EXPECTED_FILENAMES:
            raise EvidencePlanScientificReviewError(
                "Evidence Plan review bundle has an unexpected file set"
            )

        payloads: dict[str, dict[str, Any]] = {}
        contents: dict[str, bytes] = {}
        try:
            for name in ("packet", "proposal", "check", "review", "index"):
                payloads[name], contents[name] = _read_canonical_private_json(
                    target / _FILENAMES[name]
                )
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanScientificReviewError(
                "Evidence Plan review bundle is missing, unsafe, or non-canonical"
            ) from error
        for name in ("packet", "proposal", "check", "review", "index"):
            self._validate(name, payloads[name])
        try:
            for name in ("packet", "proposal", "check", "review", "index"):
                _scan_sensitive_content_for_write(
                    payloads[name],
                    contents[name],
                )
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanScientificReviewError(
                "Evidence Plan review bundle failed sensitive-content replay"
            ) from error

        review = payloads["review"]
        if (
            review["evidence_plan_scientific_review_id"]
            != evidence_plan_scientific_review_id
            or review["task_id"] != task_id
            or review["evidence_aware_plan_candidate_id"]
            != evidence_aware_plan_candidate_id
        ):
            raise EvidencePlanScientificReviewError(
                "Evidence Plan review identity differs from its bundle path"
            )

        packet = self._current_packet(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
        )
        if packet != payloads["packet"]:
            raise EvidencePlanScientificReviewError(
                "Persisted review packet differs from current candidate replay"
            )
        proposal = self._proposal_from_complete(packet, payloads["proposal"])
        check = self._deterministic_check(packet, proposal)
        if check != payloads["check"]:
            raise EvidencePlanScientificReviewError(
                "Persisted deterministic check differs from current proposal"
            )
        rebuilt_review = self._review_from_complete(
            packet,
            proposal,
            check,
            review,
        )
        if rebuilt_review != review:
            raise EvidencePlanScientificReviewError(
                "Persisted scientific review differs from deterministic replay"
            )

        references = [
            _artifact_reference(
                root=self._root,
                path=target / _FILENAMES[name],
                artifact_type=_ARTIFACT_TYPES[name],
                content=contents[name],
            )
            for name in ("packet", "proposal", "check", "review")
        ]
        index = payloads["index"]
        if (
            index["artifact_index_id"]
            != f"index_{evidence_plan_scientific_review_id}"
            or index["task_id"] != task_id
            or index["evidence_aware_plan_candidate_id"]
            != evidence_aware_plan_candidate_id
            or index["evidence_plan_review_packet_id"]
            != packet["evidence_plan_review_packet_id"]
            or index["evidence_plan_review_proposal_id"]
            != proposal["evidence_plan_review_proposal_id"]
            or index["evidence_plan_review_check_id"]
            != check["evidence_plan_review_check_id"]
            or index["evidence_plan_scientific_review_id"]
            != evidence_plan_scientific_review_id
            or index["files"] != references
            or index["credential_scan"]["status"] != "PASS"
            or index["credential_scan"]["rejected_field_names"]
            != sorted(SENSITIVE_FIELD_NAMES)
            or index["credential_scan"]["configured_value_variables_scanned"]
            != sorted(
                index["credential_scan"]["configured_value_variables_scanned"]
            )
            or not set(
                index["credential_scan"]["configured_value_variables_scanned"]
            ).issubset(_CREDENTIAL_VALUE_VARIABLES)
        ):
            raise EvidencePlanScientificReviewError(
                "Evidence Plan review Artifact index failed integrity check"
            )
        return {
            "status": review["status"],
            "review_packet": packet,
            "scientific_review_proposal": proposal,
            "deterministic_check": check,
            "scientific_review": review,
            "artifact_index": index,
            "artifacts": {
                name: reference
                for name, reference in zip(
                    ("packet", "proposal", "check", "review"),
                    references,
                    strict=True,
                )
            },
        }

    def _build_final_payloads(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        scientific_review_proposal: Mapping[str, Any],
        deterministic_check: Mapping[str, Any],
        review_submission: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        packet = self._current_packet(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
        )
        proposal = self._proposal_from_complete(
            packet,
            scientific_review_proposal,
        )
        check = self._deterministic_check(packet, proposal)
        if dict(deterministic_check) != check:
            raise EvidencePlanScientificReviewError(
                "Submitted deterministic check differs from current proposal"
            )
        review = self._review_from_submission(
            packet,
            proposal,
            check,
            review_submission,
        )
        return packet, proposal, check, review

    def _current_packet(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
    ) -> dict[str, Any]:
        task_id = request.evidence_lane.task_id
        _validate_candidate_identity(
            task_id,
            evidence_aware_plan_candidate_id,
            candidate_sha256,
        )
        try:
            candidate = self._compiler.compile(request)
        except EvidenceAwarePlanCandidateError as error:
            raise EvidencePlanScientificReviewError(
                "Cannot recompile current Evidence-aware Plan candidate"
            ) from error
        self._validate("candidate", candidate)
        if (
            candidate["evidence_aware_plan_candidate_id"]
            != evidence_aware_plan_candidate_id
            or candidate["candidate_sha256"] != candidate_sha256
        ):
            raise EvidencePlanScientificReviewError(
                "Requested candidate identity differs from current source replay"
            )
        authority = candidate["authority"]
        if (
            candidate["status"] != "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
            or candidate["next_stage"] != "PLAN_SCIENTIFIC_REVIEW_PROPOSAL"
            or authority["plan_scientific_review_gate_implemented"] is not True
            or authority["can_request_plan_scientific_review"] is not True
            or candidate["readiness"]["ready_for_plan_scientific_review_count"] != 5
            or candidate["readiness"]["blocked_node_count"] != 0
        ):
            raise EvidencePlanScientificReviewError(
                "Current candidate is not ready for Plan scientific review"
            )
        base = {
            "schema_version": "0.1.0",
            "task_id": task_id,
            "evidence_aware_plan_candidate_id": evidence_aware_plan_candidate_id,
            "candidate_sha256": candidate_sha256,
            "candidate_snapshot": candidate,
            "review_dimensions": list(REVIEW_DIMENSIONS),
            "review_scope": {
                "target_plan_schema_version": "5.0.0",
                "candidate_node_count": 5,
                "candidate_edge_count": 4,
                "assessment_target": (
                    "EXACT_READ_ONLY_EVIDENCE_IMPORT_PLAN_CANDIDATE"
                ),
                "scientific_claim_truth_assessed": False,
                "full_text_risk_of_bias_assessed": False,
                "review_instruction": (
                    "Assess whether this exact five-node Evidence import candidate "
                    "is scientifically coherent, correctly ordered, current, and "
                    "honestly bounded. Approval only advances to a separately "
                    "implemented researcher Plan approval gate; it does not assess "
                    "claim truth or authorize Plan persistence or execution."
                ),
            },
            "authority_constraints": evidence_plan_review_closed_authority(),
            "status": "PLAN_SCIENTIFIC_REVIEW_PROPOSAL_REQUIRED",
            "next_stage": "PLAN_SCIENTIFIC_REVIEW_PROPOSAL",
        }
        packet_id = "evidence_plan_review_packet_" + _sha256(
            _canonical_json_bytes(base)
        )[:20]
        packet = {
            "evidence_plan_review_packet_id": packet_id,
            **base,
        }
        self._validate("packet", packet)
        if _content_id("evidence_plan_review_packet", packet) != packet_id:
            raise EvidencePlanScientificReviewError(
                "Evidence Plan review packet identity is invalid"
            )
        return packet

    def _proposal_from_submission(
        self,
        packet: Mapping[str, Any],
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        expected = {
            "model_provenance",
            "overall_recommendation",
            "summary",
            "dimension_assessments",
            "critical_issues",
            "revision_instructions",
            "limitations",
            "confirms_scientific_claim_truth_not_assessed",
            "confirms_no_execution_or_persistence_authority",
        }
        if set(submission) != expected:
            raise EvidencePlanScientificReviewError(
                "Plan review proposal has missing or unknown fields"
            )
        provenance = _model_provenance(submission["model_provenance"])
        overall = _overall(submission["overall_recommendation"])
        dimensions = _dimension_assessments(
            submission["dimension_assessments"],
            candidate=packet["candidate_snapshot"],
        )
        _require_work_node_coverage(
            dimensions,
            packet["candidate_snapshot"],
            label="proposal",
        )
        critical = _text_list(submission["critical_issues"], "critical_issues")
        revisions = _text_list(
            submission["revision_instructions"],
            "revision_instructions",
        )
        limitations = _text_list(submission["limitations"], "limitations")
        if (
            submission["confirms_scientific_claim_truth_not_assessed"] is not True
            or submission["confirms_no_execution_or_persistence_authority"]
            is not True
        ):
            raise EvidencePlanScientificReviewError(
                "Plan review proposal must confirm the closed scientific authority"
            )
        _validate_verdict_consistency(
            overall,
            dimensions,
            critical,
            revisions,
            label="proposal",
        )
        base = {
            "schema_version": "0.1.0",
            "evidence_plan_review_packet_id": packet[
                "evidence_plan_review_packet_id"
            ],
            "review_packet_sha256": _payload_sha256(packet),
            "task_id": packet["task_id"],
            "evidence_aware_plan_candidate_id": packet[
                "evidence_aware_plan_candidate_id"
            ],
            "candidate_sha256": packet["candidate_sha256"],
            "model_provenance": provenance,
            "overall_recommendation": overall,
            "summary": _required_text(submission["summary"], "summary"),
            "dimension_assessments": dimensions,
            "critical_issues": critical,
            "revision_instructions": revisions,
            "limitations": limitations,
            "confirms_scientific_claim_truth_not_assessed": True,
            "confirms_no_execution_or_persistence_authority": True,
            "authority_constraints": evidence_plan_review_closed_authority(),
            "status": "PLAN_SCIENTIFIC_REVIEW_DETERMINISTIC_CHECK_REQUIRED",
            "next_stage": "PLAN_SCIENTIFIC_REVIEW_DETERMINISTIC_CHECK",
        }
        proposal_id = "evidence_plan_review_proposal_" + _sha256(
            _canonical_json_bytes(base)
        )[:20]
        proposal = {"evidence_plan_review_proposal_id": proposal_id, **base}
        self._validate("proposal", proposal)
        return proposal

    def _proposal_from_complete(
        self,
        packet: Mapping[str, Any],
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        try:
            submission = {
                key: proposal[key]
                for key in (
                    "model_provenance",
                    "overall_recommendation",
                    "summary",
                    "dimension_assessments",
                    "critical_issues",
                    "revision_instructions",
                    "limitations",
                    "confirms_scientific_claim_truth_not_assessed",
                    "confirms_no_execution_or_persistence_authority",
                )
            }
        except KeyError as error:
            raise EvidencePlanScientificReviewError(
                "Plan review proposal is incomplete"
            ) from error
        rebuilt = self._proposal_from_submission(packet, submission)
        if rebuilt != dict(proposal):
            raise EvidencePlanScientificReviewError(
                "Plan review proposal differs from deterministic reconstruction"
            )
        return rebuilt

    def _deterministic_check(
        self,
        packet: Mapping[str, Any],
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        candidate = packet["candidate_snapshot"]
        work_nodes = {
            node["work_node_candidate"]["work_node_id"]
            for node in candidate["nodes"]
        }
        affected = {
            work_node_id
            for item in proposal["dimension_assessments"]
            for work_node_id in item["affected_work_node_ids"]
        }
        if not affected.issubset(work_nodes):
            raise EvidencePlanScientificReviewError(
                "Plan review proposal references an unknown WorkNode"
            )
        if any(
            node["candidate_status"] != "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
            or node["completion_source_chain_ready"] is not True
            or node["decision_binding"] is None
            or node["decision_binding"]["action"] != "APPROVE"
            for node in candidate["nodes"]
        ):
            raise EvidencePlanScientificReviewError(
                "Candidate node source or decision chain is not review-ready"
            )
        if any(edge["identity_status"] != "RESOLVED" for edge in candidate["edges"]):
            raise EvidencePlanScientificReviewError(
                "Candidate dependency identities are not resolved"
            )
        base = {
            "schema_version": "0.1.0",
            "evidence_plan_review_packet_id": packet[
                "evidence_plan_review_packet_id"
            ],
            "review_packet_sha256": _payload_sha256(packet),
            "evidence_plan_review_proposal_id": proposal[
                "evidence_plan_review_proposal_id"
            ],
            "review_proposal_sha256": _payload_sha256(proposal),
            "task_id": packet["task_id"],
            "evidence_aware_plan_candidate_id": packet[
                "evidence_aware_plan_candidate_id"
            ],
            "candidate_sha256": packet["candidate_sha256"],
            "checks": list(DETERMINISTIC_CHECKS),
            "status": "PASS",
            "can_request_independent_review": True,
            "authority_constraints": evidence_plan_review_closed_authority(),
        }
        check_id = "evidence_plan_review_check_" + _sha256(
            _canonical_json_bytes(base)
        )[:20]
        check = {"evidence_plan_review_check_id": check_id, **base}
        self._validate("check", check)
        return check

    def _review_from_submission(
        self,
        packet: Mapping[str, Any],
        proposal: Mapping[str, Any],
        check: Mapping[str, Any],
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        expected = {
            "reviewer_provenance",
            "overall_verdict",
            "review_summary",
            "dimension_reviews",
            "critical_issues",
            "revision_instructions",
            "independent_review",
            "proposal_reviewed",
        }
        if set(submission) != expected:
            raise EvidencePlanScientificReviewError(
                "Independent Plan review has missing or unknown fields"
            )
        if (
            submission["independent_review"] is not True
            or submission["proposal_reviewed"] is not True
        ):
            raise EvidencePlanScientificReviewError(
                "Plan review must be independent and must inspect the proposal"
            )
        reviewer = _model_provenance(submission["reviewer_provenance"])
        if _model_identity(reviewer) == _model_identity(
            proposal["model_provenance"]
        ):
            raise EvidencePlanScientificReviewError(
                "Independent reviewer must differ from the proposal model"
            )
        overall = _overall(submission["overall_verdict"])
        dimensions = _dimension_assessments(
            submission["dimension_reviews"],
            candidate=packet["candidate_snapshot"],
        )
        _require_work_node_coverage(
            dimensions,
            packet["candidate_snapshot"],
            label="review",
        )
        critical = _text_list(submission["critical_issues"], "critical_issues")
        revisions = _text_list(
            submission["revision_instructions"],
            "revision_instructions",
        )
        _validate_verdict_consistency(
            overall,
            dimensions,
            critical,
            revisions,
            label="review",
        )
        proposal_verdicts = {
            item["dimension"]: item["verdict"]
            for item in proposal["dimension_assessments"]
        }
        review_verdicts = {
            item["dimension"]: item["verdict"] for item in dimensions
        }
        disposition = (
            "BLOCK"
            if overall == "BLOCK"
            else "AGREE"
            if overall == proposal["overall_recommendation"]
            and review_verdicts == proposal_verdicts
            else "OVERRIDE"
        )
        status, next_stage = {
            "APPROVE": (
                "RESEARCHER_PLAN_APPROVAL_GATE_NOT_IMPLEMENTED",
                "IMPLEMENT_RESEARCHER_PLAN_APPROVAL_GATE",
            ),
            "REVISE": (
                "PLAN_CANDIDATE_REVISION_REQUIRED",
                "REBUILD_EVIDENCE_PLAN_CANDIDATE",
            ),
            "BLOCK": (
                "PLAN_CANDIDATE_BLOCKED",
                "RESOLVE_BLOCKING_SCIENTIFIC_ISSUES",
            ),
        }[overall]
        base = {
            "schema_version": "0.1.0",
            "evidence_plan_review_packet_id": packet[
                "evidence_plan_review_packet_id"
            ],
            "review_packet_sha256": _payload_sha256(packet),
            "evidence_plan_review_proposal_id": proposal[
                "evidence_plan_review_proposal_id"
            ],
            "review_proposal_sha256": _payload_sha256(proposal),
            "evidence_plan_review_check_id": check[
                "evidence_plan_review_check_id"
            ],
            "review_check_sha256": _payload_sha256(check),
            "task_id": packet["task_id"],
            "evidence_aware_plan_candidate_id": packet[
                "evidence_aware_plan_candidate_id"
            ],
            "candidate_sha256": packet["candidate_sha256"],
            "independent_review": True,
            "proposal_reviewed": True,
            "reviewer_provenance": reviewer,
            "proposal_disposition": disposition,
            "overall_verdict": overall,
            "review_summary": _required_text(
                submission["review_summary"],
                "review_summary",
            ),
            "dimension_reviews": dimensions,
            "critical_issues": critical,
            "revision_instructions": revisions,
            "status": status,
            "next_stage": next_stage,
            "authority": evidence_plan_review_final_authority(),
        }
        review_id = "evidence_plan_scientific_review_" + _sha256(
            _canonical_json_bytes(base)
        )[:20]
        review = {"evidence_plan_scientific_review_id": review_id, **base}
        self._validate("review", review)
        return review

    def _review_from_complete(
        self,
        packet: Mapping[str, Any],
        proposal: Mapping[str, Any],
        check: Mapping[str, Any],
        review: Mapping[str, Any],
    ) -> dict[str, Any]:
        try:
            submission = {
                key: review[key]
                for key in (
                    "reviewer_provenance",
                    "overall_verdict",
                    "review_summary",
                    "dimension_reviews",
                    "critical_issues",
                    "revision_instructions",
                    "independent_review",
                    "proposal_reviewed",
                )
            }
        except KeyError as error:
            raise EvidencePlanScientificReviewError(
                "Independent Plan review is incomplete"
            ) from error
        rebuilt = self._review_from_submission(
            packet,
            proposal,
            check,
            submission,
        )
        if rebuilt != dict(review):
            raise EvidencePlanScientificReviewError(
                "Independent Plan review differs from deterministic reconstruction"
            )
        return rebuilt

    def _validate(self, name: str, payload: Mapping[str, Any]) -> None:
        try:
            self._validators[name].validate(dict(payload))
        except (KeyError, ValidationError) as error:
            raise EvidencePlanScientificReviewError(
                f"Evidence Plan {name} failed schema validation"
            ) from error

    def _bundle(self, task_id: str, candidate_id: str) -> Path:
        _validate_candidate_identity(task_id, candidate_id, "0" * 64)
        target = self._root / task_id / "evidence_plan_scientific_reviews" / candidate_id
        if not target.is_relative_to(self._root):
            raise EvidencePlanScientificReviewError(
                "Evidence Plan review bundle path escapes run root"
            )
        return target

    def _existing_review_id(self, target: Path) -> str:
        try:
            _assert_no_symlink_components(target, root=self._root)
            review, _ = _read_canonical_private_json(
                target / _FILENAMES["review"]
            )
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanScientificReviewError(
                "Existing Evidence Plan review bundle is unsafe"
            ) from error
        self._validate("review", review)
        review_id = review.get("evidence_plan_scientific_review_id")
        if not isinstance(review_id, str) or not _REVIEW_ID.fullmatch(review_id):
            raise EvidencePlanScientificReviewError(
                "Existing Evidence Plan review identity is invalid"
            )
        return review_id

    def _lock_path(self, task_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
            raise EvidencePlanScientificReviewError(
                "Invalid Evidence Plan review task identity"
            )
        return self._root / task_id / ".evidence_plan_scientific_reviews.lock"


def _proposal_model_request(packet: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "system_rules": (
            "Assess the exact Evidence-aware Plan candidate, not the truth of its "
            "scientific claim. Review every fixed dimension and every candidate "
            "WorkNode. Do not add capabilities, change source facts, claim that any "
            "analysis ran, or grant persistence/execution authority. Return only "
            "the declared structured proposal."
        ),
        "review_packet": dict(packet),
        "output_contract": _proposal_output_contract(),
    }


def _independent_review_model_request(
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    check: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "system_rules": (
            "Independently review the exact candidate and the checked proposal. "
            "Do not defer to the proposal. Review all fixed dimensions and all "
            "affected WorkNode identities. APPROVE only when every dimension passes. "
            "Approval does not assess claim truth and cannot persist or execute a Plan. "
            "Return only the declared structured review."
        ),
        "review_packet": dict(packet),
        "scientific_review_proposal": dict(proposal),
        "deterministic_check": dict(check),
        "output_contract": _review_output_contract(),
    }


def _proposal_output_contract() -> dict[str, Any]:
    return {
        "model_provenance": _provenance_contract(),
        "overall_recommendation": "APPROVE | REVISE | BLOCK",
        "summary": "bounded scientific rationale",
        "dimension_assessments": _dimension_contract(),
        "critical_issues": ["required when BLOCK"],
        "revision_instructions": ["required when REVISE"],
        "limitations": ["remaining limitations; may be empty"],
        "confirms_scientific_claim_truth_not_assessed": True,
        "confirms_no_execution_or_persistence_authority": True,
    }


def _review_output_contract() -> dict[str, Any]:
    return {
        "reviewer_provenance": _provenance_contract(),
        "overall_verdict": "APPROVE | REVISE | BLOCK",
        "review_summary": "independent bounded rationale",
        "dimension_reviews": _dimension_contract(),
        "critical_issues": ["required when BLOCK"],
        "revision_instructions": ["required when REVISE"],
        "independent_review": True,
        "proposal_reviewed": True,
    }


def _dimension_contract() -> list[dict[str, Any]]:
    return [
        {
            "dimension": dimension,
            "verdict": "PASS | REVISE | BLOCK",
            "rationale": "candidate-grounded rationale",
            "affected_work_node_ids": ["only exact candidate work_<16hex> IDs"],
        }
        for dimension in REVIEW_DIMENSIONS
    ]


def _provenance_contract() -> dict[str, str]:
    return {
        "provider": "actual provider or host family",
        "model": "actual model identifier",
        "mode": "CODEX_HOST | CLAUDE_CODE_HOST | PROVIDER_API | OTHER_HOST",
        "reasoning_effort": "actual configured effort or not_applicable",
    }


def _dimension_assessments(
    value: Any,
    *,
    candidate: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise EvidencePlanScientificReviewError(
            "Every Plan review dimension must be supplied"
        )
    if len(value) != len(REVIEW_DIMENSIONS):
        raise EvidencePlanScientificReviewError(
            "Plan review must assess exactly eight fixed dimensions"
        )
    work_node_ids = {
        node["work_node_candidate"]["work_node_id"]
        for node in candidate["nodes"]
        if isinstance(node.get("work_node_candidate"), Mapping)
    }
    parsed: list[dict[str, Any]] = []
    for expected_dimension, raw in zip(REVIEW_DIMENSIONS, value, strict=True):
        if not isinstance(raw, Mapping) or set(raw) != {
            "dimension",
            "verdict",
            "rationale",
            "affected_work_node_ids",
        }:
            raise EvidencePlanScientificReviewError(
                "Plan review dimension has missing or unknown fields"
            )
        if raw["dimension"] != expected_dimension:
            raise EvidencePlanScientificReviewError(
                "Plan review dimensions must use the fixed order"
            )
        verdict = str(raw["verdict"]).strip().upper()
        if verdict not in _ALLOWED_VERDICTS:
            raise EvidencePlanScientificReviewError(
                "Invalid Plan review dimension verdict"
            )
        affected_raw = raw["affected_work_node_ids"]
        if not isinstance(affected_raw, Sequence) or isinstance(
            affected_raw,
            (str, bytes),
        ):
            raise EvidencePlanScientificReviewError(
                "affected_work_node_ids must be an array"
            )
        if not affected_raw:
            raise EvidencePlanScientificReviewError(
                "Every Plan review dimension must name at least one WorkNode"
            )
        affected = sorted({_required_text(item, "work_node_id") for item in affected_raw})
        if len(affected) != len(affected_raw) or not set(affected).issubset(
            work_node_ids
        ):
            raise EvidencePlanScientificReviewError(
                "Plan review references a duplicate or unknown WorkNode"
            )
        parsed.append(
            {
                "dimension": expected_dimension,
                "verdict": verdict,
                "rationale": _required_text(raw["rationale"], "rationale"),
                "affected_work_node_ids": affected,
            }
        )
    return parsed


def _validate_verdict_consistency(
    overall: str,
    dimensions: Sequence[Mapping[str, Any]],
    critical_issues: Sequence[str],
    revision_instructions: Sequence[str],
    *,
    label: str,
) -> None:
    verdicts = {str(item["verdict"]) for item in dimensions}
    if overall == "APPROVE":
        if verdicts != {"PASS"} or critical_issues or revision_instructions:
            raise EvidencePlanScientificReviewError(
                f"APPROVE {label} requires all PASS and no critical/revision items"
            )
    elif overall == "REVISE":
        if (
            "BLOCK" in verdicts
            or "REVISE" not in verdicts
            or critical_issues
            or not revision_instructions
        ):
            raise EvidencePlanScientificReviewError(
                f"REVISE {label} requires a REVISE dimension, no critical issues, "
                "and instructions"
            )
    elif "BLOCK" not in verdicts or not critical_issues:
        raise EvidencePlanScientificReviewError(
            f"BLOCK {label} requires a BLOCK dimension and critical issue"
        )


def _require_work_node_coverage(
    dimensions: Sequence[Mapping[str, Any]],
    candidate: Mapping[str, Any],
    *,
    label: str,
) -> None:
    expected = {
        node["work_node_candidate"]["work_node_id"]
        for node in candidate["nodes"]
    }
    covered = {
        work_node_id
        for item in dimensions
        for work_node_id in item["affected_work_node_ids"]
    }
    if covered != expected:
        raise EvidencePlanScientificReviewError(
            f"Plan scientific review {label} must cover all five WorkNodes"
        )


def _model_provenance(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {
        "provider",
        "model",
        "mode",
        "reasoning_effort",
    }:
        raise EvidencePlanScientificReviewError(
            "Model provenance has missing or unknown fields"
        )
    mode = str(value["mode"]).strip().upper()
    if mode not in _ALLOWED_MODES:
        raise EvidencePlanScientificReviewError("Invalid model provenance mode")
    return {
        "provider": _required_text(value["provider"], "provider"),
        "model": _required_text(value["model"], "model"),
        "mode": mode,
        "reasoning_effort": _required_text(
            value["reasoning_effort"],
            "reasoning_effort",
        ),
    }


def _model_identity(value: Mapping[str, Any]) -> str:
    """Compare model identity independently of caller-controlled host labels."""

    return _normalized_actor(str(value["model"]))


def _normalized_actor(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(
        char
        for char in normalized
        if char.isalnum() and unicodedata.category(char) != "Cf"
    )


def _overall(value: Any) -> str:
    overall = str(value).strip().upper()
    if overall not in _ALLOWED_OVERALL:
        raise EvidencePlanScientificReviewError(
            "Invalid overall Plan scientific review verdict"
        )
    return overall


def _text_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise EvidencePlanScientificReviewError(f"{label} must be an array")
    result = [_required_text(item, label) for item in value]
    if len(result) != len(set(result)):
        raise EvidencePlanScientificReviewError(f"{label} must be unique")
    return result


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvidencePlanScientificReviewError(f"{label} must not be empty")
    text = " ".join(value.split())
    if len(text) > 4000:
        raise EvidencePlanScientificReviewError(f"{label} is too long")
    return text


def _validate_candidate_identity(
    task_id: str,
    candidate_id: str,
    candidate_sha256: str,
) -> None:
    if (
        not _TASK_ID.fullmatch(task_id)
        or task_id in {".", ".."}
        or ".." in task_id
        or not _CANDIDATE_ID.fullmatch(candidate_id)
        or not _SHA256.fullmatch(candidate_sha256)
    ):
        raise EvidencePlanScientificReviewError(
            "Invalid Evidence-aware Plan candidate identity"
        )


def _content_id(prefix: str, payload: Mapping[str, Any]) -> str:
    field = f"{prefix}_id"
    base = dict(payload)
    base.pop(field, None)
    return f"{prefix}_{_sha256(_canonical_json_bytes(base))[:20]}"


def _payload_sha256(payload: Mapping[str, Any]) -> str:
    return _sha256(_canonical_json_bytes(dict(payload)))


def _canonical_utc(value: datetime) -> str:
    if value.tzinfo is None:
        raise EvidencePlanScientificReviewError(
            "Evidence Plan review timestamp must be timezone-aware"
        )
    return value.astimezone(UTC).isoformat()


def _load_validator(path: Path) -> Draft202012Validator:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
    except (OSError, json.JSONDecodeError, SchemaError) as error:
        raise EvidencePlanScientificReviewError(
            f"Evidence Plan review Schema is unavailable: {path.name}"
        ) from error
    return Draft202012Validator(schema, format_checker=FormatChecker())
