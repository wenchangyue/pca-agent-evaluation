"""Deterministic PubMed query-semantic validation over persisted ESearch data."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ATTEMPT_ID = re.compile(r"^evidence_network_attempt_[0-9a-f]{16}$")
_VALIDATION_ID = re.compile(r"^query_semantic_validation_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BOOLEAN = {"AND", "OR", "NOT"}
_FIELD_ALIASES = {
    "title/abstract": "Title/Abstract",
    "tiab": "Title/Abstract",
    "mesh terms": "MeSH Terms",
    "mesh": "MeSH Terms",
}
_UNSUPPORTED_TERM_CHARS = re.compile(r"[*~{}:]")
_VALIDATION_FILE = "query_semantic_validation_report.json"
_INDEX_FILE = "artifact_index.json"


class QuerySemanticValidationError(RuntimeError):
    """Raised when a query-semantic Artifact cannot be trusted."""

    def __init__(self, message: str, *, reason_code: str | None = None) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class QuerySemanticProofFailureCode(StrEnum):
    REPORT_MISSING = "QUERY_SEMANTIC_REPORT_MISSING"
    REPORT_NOT_PASS = "QUERY_SEMANTIC_REPORT_NOT_PASS"
    REPORT_TAMPERED = "QUERY_SEMANTIC_REPORT_TAMPERED"
    SOURCE_DRIFT = "QUERY_SEMANTIC_SOURCE_DRIFT"


class QuerySemanticValidationMode(StrEnum):
    PROSPECTIVE_GATE = "PROSPECTIVE_GATE"
    RETROSPECTIVE_AUDIT = "RETROSPECTIVE_AUDIT"


class QuerySemanticValidationStatus(StrEnum):
    PASS = "PASS"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class QueryLeaf:
    leaf_id: str
    term: str
    quoted: bool
    field: str
    boolean_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class QueryNode:
    kind: str
    leaf: QueryLeaf | None = None
    children: tuple[QueryNode, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "LEAF":
            if self.leaf is None:
                raise QuerySemanticValidationError("Query leaf node lacks a leaf")
            return {"kind": "LEAF", "leaf": self.leaf.to_dict()}
        return {
            "kind": self.kind,
            "children": [child.to_dict() for child in self.children],
        }


@dataclass(frozen=True, slots=True)
class QuerySemanticContract:
    schema_version: str
    parser_version: str
    validation_mode: QuerySemanticValidationMode
    approved_query: str
    approved_query_sha256: str
    compile_status: str
    reason_codes: tuple[str, ...]
    canonical_ast: dict[str, Any] | None
    canonical_ast_sha256: str | None
    leaves: tuple[dict[str, Any], ...]
    requires_exact_boolean_topology: bool
    allows_automatic_term_mapping: bool
    contract_sha256: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["validation_mode"] = self.validation_mode.value
        payload["reason_codes"] = list(self.reason_codes)
        payload["leaves"] = [dict(item) for item in self.leaves]
        return payload


@dataclass(frozen=True, slots=True)
class PubMedQueryDiagnostics:
    schema_version: str
    query_translation_present: bool
    query_translation: str
    phrases_ignored: tuple[str, ...]
    quoted_phrases_not_found: tuple[str, ...]
    output_messages: tuple[str, ...]
    error_items: tuple[dict[str, str], ...]
    unknown_diagnostic_keys: tuple[str, ...]
    reason_codes: tuple[str, ...]
    raw_esearch_artifact: dict[str, Any]
    diagnostics_sha256: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["phrases_ignored"] = list(self.phrases_ignored)
        payload["quoted_phrases_not_found"] = list(self.quoted_phrases_not_found)
        payload["output_messages"] = list(self.output_messages)
        payload["error_items"] = [dict(item) for item in self.error_items]
        payload["unknown_diagnostic_keys"] = list(self.unknown_diagnostic_keys)
        payload["reason_codes"] = list(self.reason_codes)
        return payload


@dataclass(frozen=True, slots=True)
class QuerySemanticValidationReport:
    schema_version: str
    validation_id: str
    validation_sha256: str
    validation_mode: QuerySemanticValidationMode
    task_id: str
    attempt_id: str
    generation: int
    contract: dict[str, Any]
    candidate_id: str
    candidate_sha256: str
    decision_id: str
    decision_artifact: dict[str, Any]
    execution_release_id: str
    execution_release_sha256: str
    execution_release_artifact: dict[str, Any]
    search_manifest_id: str
    search_manifest_artifact: dict[str, Any]
    raw_esearch_artifact: dict[str, Any]
    approved_query: str
    observed_query_translation: str
    observed_ast: dict[str, Any] | None
    observed_ast_sha256: str | None
    leaf_results: tuple[dict[str, str], ...]
    boolean_topology_result: str
    diagnostics: dict[str, Any]
    status: QuerySemanticValidationStatus
    reason_codes: tuple[str, ...]
    can_proceed_to_citation_verification: bool
    can_support_managed_relevance_entry: bool
    trust_boundary: str
    validator_name: str
    validator_version: str
    evaluated_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["validation_mode"] = self.validation_mode.value
        payload["status"] = self.status.value
        payload["leaf_results"] = [dict(item) for item in self.leaf_results]
        payload["reason_codes"] = list(self.reason_codes)
        return payload


@dataclass(frozen=True, slots=True)
class QuerySemanticValidationBundle:
    report: QuerySemanticValidationReport
    report_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class _TokenKind(StrEnum):
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    OPERATOR = "OPERATOR"
    LEAF = "LEAF"


@dataclass(frozen=True, slots=True)
class _Token:
    kind: _TokenKind
    value: Any


class _Parser:
    def __init__(self, query: str) -> None:
        self._tokens = _tokenize(query)
        self._index = 0

    def parse(self) -> QueryNode:
        if not self._tokens:
            raise ValueError("empty query")
        node = self._parse_expression()
        if self._index != len(self._tokens):
            raise ValueError("unexpected query token")
        return _with_paths(node)

    def _parse_expression(self) -> QueryNode:
        node = self._parse_primary()
        while True:
            token = self._peek()
            if token is None or token.kind is not _TokenKind.OPERATOR:
                return node
            self._index += 1
            node = _combine_left_to_right(
                node,
                str(token.value),
                self._parse_primary(),
            )

    def _parse_primary(self) -> QueryNode:
        if self._accept(_TokenKind.LPAREN):
            node = self._parse_expression()
            if not self._accept(_TokenKind.RPAREN):
                raise ValueError("unclosed query parenthesis")
            return node
        token = self._peek()
        if token is None or token.kind is not _TokenKind.LEAF:
            raise ValueError("query leaf expected")
        self._index += 1
        term, quoted, field = token.value
        return QueryNode(
            kind="LEAF",
            leaf=QueryLeaf(
                leaf_id="",
                term=term,
                quoted=quoted,
                field=field,
                boolean_path="",
            ),
        )

    def _peek(self) -> _Token | None:
        return self._tokens[self._index] if self._index < len(self._tokens) else None

    def _accept(self, kind: _TokenKind) -> bool:
        token = self._peek()
        if token is None or token.kind is not kind:
            return False
        self._index += 1
        return True


def compile_query_semantic_contract(
    query: str,
    *,
    validation_mode: QuerySemanticValidationMode | str,
) -> QuerySemanticContract:
    """Compile the bounded explicit-field Boolean grammar into a closed contract."""

    mode = QuerySemanticValidationMode(validation_mode)
    normalized_query = str(query).strip()
    reasons: set[str] = set()
    ast: QueryNode | None = None
    try:
        ast = _Parser(normalized_query).parse()
    except ValueError:
        reasons.add("QUERY_AST_PARSE_FAILED")
    if ast is not None:
        for leaf in _leaves(ast):
            if " " in leaf.term and not leaf.quoted:
                reasons.update({"QUERY_CONTRACT_UNSUPPORTED", "UNQUOTED_MULTIWORD_TERM"})
    compile_status = (
        "SUPPORTED"
        if not reasons
        else (
            "UNSUPPORTED_FOR_PROSPECTIVE_GATE"
            if mode is QuerySemanticValidationMode.RETROSPECTIVE_AUDIT
            else "BLOCKED"
        )
    )
    ast_payload = ast.to_dict() if ast is not None else None
    ast_sha = _payload_sha(ast_payload) if ast_payload is not None else None
    identity = {
        "schema_version": "0.1.0",
        "parser_version": "pubmed_explicit_field_boolean_v1",
        "validation_mode": mode.value,
        "approved_query": normalized_query,
        "approved_query_sha256": hashlib.sha256(normalized_query.encode()).hexdigest(),
        "compile_status": compile_status,
        "reason_codes": sorted(reasons),
        "canonical_ast": ast_payload,
        "canonical_ast_sha256": ast_sha,
        "leaves": [leaf.to_dict() for leaf in _leaves(ast)] if ast else [],
        "requires_exact_boolean_topology": True,
        "allows_automatic_term_mapping": False,
    }
    return QuerySemanticContract(
        **{
            **identity,
            "validation_mode": mode,
            "reason_codes": tuple(sorted(reasons)),
            "leaves": tuple(identity["leaves"]),
            "contract_sha256": _payload_sha(identity),
        }
    )


def extract_pubmed_query_diagnostics(
    raw_payload: Mapping[str, Any],
    *,
    raw_esearch_artifact: Mapping[str, Any],
) -> PubMedQueryDiagnostics:
    """Extract closed ESearch diagnostics without interpreting message text."""

    reasons: set[str] = set()
    result = raw_payload.get("esearchresult")
    if not isinstance(result, Mapping):
        reasons.add("NCBI_QUERY_RESPONSE_MALFORMED")
        result = {}
    present = "querytranslation" in result
    translation = str(result.get("querytranslation", "")).strip()
    warning = result.get("warninglist", {})
    if warning is None:
        warning = {}
    if not isinstance(warning, Mapping):
        reasons.add("NCBI_WARNINGLIST_MALFORMED")
        warning = {}
    error = result.get("errorlist", {})
    if error is None:
        error = {}
    if not isinstance(error, Mapping):
        reasons.add("NCBI_ERRORLIST_MALFORMED")
        error = {}
    known_warning = {
        "phrasesignored",
        "quotedphrasesnotfound",
        "outputmessages",
    }
    unknown = tuple(sorted(str(key) for key in set(warning) - known_warning))
    phrases_ignored, ignored_malformed = _diagnostic_strings(warning.get("phrasesignored", []))
    quoted_not_found, quoted_malformed = _diagnostic_strings(
        warning.get("quotedphrasesnotfound", [])
    )
    output_messages, output_malformed = _diagnostic_strings(warning.get("outputmessages", []))
    if ignored_malformed or quoted_malformed or output_malformed:
        reasons.add("NCBI_DIAGNOSTIC_LIST_MALFORMED")
    errors = tuple(
        {"code": str(key), "message": str(value)}
        for key, value in sorted(error.items(), key=lambda item: str(item[0]))
    )
    identity = {
        "schema_version": "0.1.0",
        "query_translation_present": present,
        "query_translation": translation,
        "phrases_ignored": list(phrases_ignored),
        "quoted_phrases_not_found": list(quoted_not_found),
        "output_messages": list(output_messages),
        "error_items": list(errors),
        "unknown_diagnostic_keys": list(unknown),
        "reason_codes": sorted(reasons),
        "raw_esearch_artifact": dict(raw_esearch_artifact),
    }
    return PubMedQueryDiagnostics(
        **{
            **identity,
            "phrases_ignored": tuple(identity["phrases_ignored"]),
            "quoted_phrases_not_found": tuple(identity["quoted_phrases_not_found"]),
            "output_messages": tuple(identity["output_messages"]),
            "error_items": errors,
            "unknown_diagnostic_keys": unknown,
            "reason_codes": tuple(sorted(reasons)),
            "diagnostics_sha256": _payload_sha(identity),
        }
    )


@dataclass(frozen=True, slots=True)
class QuerySemanticAssessment:
    """Pure semantic result; no task, researcher or network authorization."""

    status: QuerySemanticValidationStatus
    reason_codes: tuple[str, ...]
    observed_ast: dict[str, Any] | None
    leaf_results: tuple[dict[str, str], ...]
    boolean_topology_result: str
    prospective_pass: bool


def evaluate_query_semantics(
    *,
    contract: QuerySemanticContract,
    diagnostics: PubMedQueryDiagnostics,
    search_manifest_query_translation: str,
    comparison_version: str = "EXACT_V1",
) -> QuerySemanticAssessment:
    """Reuse the exact AST checks without fabricating legacy approval records.

    The caller still has to verify raw source bytes and bind this assessment to
    its actual authority and native execution journal before further execution.
    """
    if comparison_version not in {"EXACT_V1", "PUBMED_ASCII_CASE_V2"}:
        raise ValueError("Unsupported query comparison version")
    reasons = set(contract.reason_codes) | set(diagnostics.reason_codes)
    translation = diagnostics.query_translation
    if not diagnostics.query_translation_present:
        reasons.add("QUERY_TRANSLATION_MISSING")
    elif not translation:
        reasons.add("QUERY_TRANSLATION_EMPTY")
    if translation != search_manifest_query_translation:
        reasons.add("RAW_QUERY_TRANSLATION_MISMATCH")
    if diagnostics.phrases_ignored:
        reasons.add("PHRASE_IGNORED")
    if diagnostics.quoted_phrases_not_found:
        reasons.add("QUOTED_PHRASE_NOT_FOUND")
    if diagnostics.error_items:
        reasons.add("NCBI_QUERY_ERROR")
    review_only = bool(diagnostics.output_messages or diagnostics.unknown_diagnostic_keys)
    if review_only:
        reasons.add("NCBI_DIAGNOSTIC_REVIEW_REQUIRED")

    observed: QueryNode | None = None
    if translation:
        try:
            observed = _Parser(translation).parse()
        except ValueError:
            reasons.add("QUERY_AST_PARSE_FAILED")
    leaf_results: tuple[dict[str, str], ...] = ()
    topology = "NOT_EVALUATED"
    if contract.canonical_ast is not None and observed is not None:
        approved_ast = _node_from_dict(contract.canonical_ast)
        comparison_observed = observed
        if comparison_version == "PUBMED_ASCII_CASE_V2":
            approved_ast = _ascii_case_comparison_tree(approved_ast)
            comparison_observed = _ascii_case_comparison_tree(observed)
        leaf_results = _compare_leaves(approved_ast, comparison_observed)
        if any(item["result"] == "DROPPED" for item in leaf_results):
            reasons.add("REQUIRED_QUERY_LEAF_DROPPED")
        if any(item["result"].startswith("CHANGED_") for item in leaf_results):
            reasons.add("REQUIRED_QUERY_LEAF_CHANGED")
        if _semantic_ast(approved_ast) != _semantic_ast(comparison_observed):
            reasons.add("BOOLEAN_TOPOLOGY_CHANGED")
            if any(item["result"] == "DROPPED" for item in leaf_results) or _branch_count(
                observed
            ) < _branch_count(approved_ast):
                reasons.add("REQUIRED_BOOLEAN_BRANCH_DROPPED")
            topology = "CHANGED"
        else:
            topology = "PRESERVED"
    observed_payload = observed.to_dict() if observed is not None else None
    if reasons:
        status = (
            QuerySemanticValidationStatus.REVIEW_REQUIRED
            if reasons == {"NCBI_DIAGNOSTIC_REVIEW_REQUIRED"}
            else QuerySemanticValidationStatus.BLOCKED
        )
    else:
        status = QuerySemanticValidationStatus.PASS
    can_proceed = (
        contract.validation_mode is QuerySemanticValidationMode.PROSPECTIVE_GATE
        and status is QuerySemanticValidationStatus.PASS
    )
    return QuerySemanticAssessment(status, tuple(sorted(reasons)), observed_payload,
                                   leaf_results, topology, can_proceed)


def build_query_semantic_validation_report(
    *,
    contract: QuerySemanticContract,
    diagnostics: PubMedQueryDiagnostics,
    task_id: str,
    attempt_id: str,
    generation: int,
    candidate_id: str,
    candidate_sha256: str,
    decision_id: str,
    decision_artifact: Mapping[str, Any],
    execution_release_id: str,
    execution_release_sha256: str,
    execution_release_artifact: Mapping[str, Any],
    search_manifest_id: str,
    search_manifest_query_translation: str,
    search_manifest_artifact: Mapping[str, Any],
    evaluated_at_utc: str,
) -> QuerySemanticValidationReport:
    """Bind the shared deterministic assessment to the unchanged legacy report."""
    _validate_identity(task_id, attempt_id, generation)
    assessment = evaluate_query_semantics(
        contract=contract, diagnostics=diagnostics,
        search_manifest_query_translation=search_manifest_query_translation,
    )
    status, reasons = assessment.status, assessment.reason_codes
    observed_payload, leaf_results = assessment.observed_ast, assessment.leaf_results
    topology, can_proceed = assessment.boolean_topology_result, assessment.prospective_pass
    translation = diagnostics.query_translation
    identity = {
        "validation_mode": contract.validation_mode.value,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "generation": generation,
        "contract_sha256": contract.contract_sha256,
        "search_manifest_sha256": str(search_manifest_artifact["sha256"]),
        "raw_esearch_artifact_sha256": str(diagnostics.raw_esearch_artifact["sha256"]),
    }
    validation_id = "query_semantic_validation_" + _payload_sha(identity)[:16]
    body = {
        "schema_version": "0.1.0",
        "validation_id": validation_id,
        "validation_mode": contract.validation_mode.value,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "generation": generation,
        "contract": contract.to_dict(),
        "candidate_id": candidate_id,
        "candidate_sha256": candidate_sha256,
        "decision_id": decision_id,
        "decision_artifact": dict(decision_artifact),
        "execution_release_id": execution_release_id,
        "execution_release_sha256": execution_release_sha256,
        "execution_release_artifact": dict(execution_release_artifact),
        "search_manifest_id": search_manifest_id,
        "search_manifest_artifact": dict(search_manifest_artifact),
        "raw_esearch_artifact": dict(diagnostics.raw_esearch_artifact),
        "approved_query": contract.approved_query,
        "observed_query_translation": translation,
        "observed_ast": observed_payload,
        "observed_ast_sha256": (
            _payload_sha(observed_payload) if observed_payload is not None else None
        ),
        "leaf_results": list(leaf_results),
        "boolean_topology_result": topology,
        "diagnostics": diagnostics.to_dict(),
        "status": status.value,
        "reason_codes": sorted(reasons),
        "can_proceed_to_citation_verification": can_proceed,
        "can_support_managed_relevance_entry": can_proceed,
        "trust_boundary": "UNTRUSTED_EXTERNAL_DATA_VALIDATED_DETERMINISTICALLY",
        "validator_name": "pca_pubmed_query_semantic_validator",
        "validator_version": "0.1.0",
        "evaluated_at_utc": evaluated_at_utc,
    }
    validation_sha = _payload_sha(body)
    return QuerySemanticValidationReport(
        **{
            **body,
            "validation_sha256": validation_sha,
            "validation_mode": contract.validation_mode,
            "leaf_results": leaf_results,
            "status": status,
            "reason_codes": tuple(sorted(reasons)),
        }
    )


def audit_persisted_search_query_semantics(
    *,
    runs_root: Path,
    task_id: str,
    attempt_id: str,
    generation: int,
    validation_mode: QuerySemanticValidationMode | str,
) -> QuerySemanticValidationBundle:
    """Deep-verify persisted authority and save one exact semantic report."""

    from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
    from pca_research_agent.evidence.entry_store import EvidenceEntryBundleStore
    from pca_research_agent.evidence.network_attempt import (
        EvidenceNetworkAttemptEventType,
        EvidenceNetworkAttemptStore,
    )
    from pca_research_agent.evidence.network_release import EvidenceNetworkReleaseStore

    mode = QuerySemanticValidationMode(validation_mode)
    _validate_identity(task_id, attempt_id, generation)
    root = runs_root.expanduser().resolve()
    attempt = EvidenceNetworkAttemptStore(root).load(
        task_id=task_id,
        attempt_id=attempt_id,
    )
    context = attempt.context
    release = EvidenceNetworkReleaseStore(root).load(
        task_id=task_id,
        release_id=context.execution_release_id,
    )
    if mode is QuerySemanticValidationMode.PROSPECTIVE_GATE and (
        release.release.schema_version not in {"0.2.0", "0.3.0"}
    ):
        raise QuerySemanticValidationError(
            "Legacy execution release cannot authorize a prospective semantic gate"
        )
    entry = EvidenceEntryBundleStore(root).load(
        task_id=task_id,
        evidence_entry_bundle_id=context.evidence_entry_bundle_id,
    )
    candidate = entry.candidate
    if (
        context.execution_release_artifact != release.release_artifact
        or context.execution_release_sha256 != release.release.release_sha256
        or context.decision_id != release.release.decision_id
        or context.decision_artifact != release.release.decision_artifact
        or release.release.candidate_id != candidate.candidate_id
        or release.release.candidate_sha256 != candidate.candidate_sha256
        or release.release.evidence_entry_bundle_id != entry.evidence_entry_bundle_id
    ):
        raise QuerySemanticValidationError(
            "Query semantic authority differs from the approved release"
        )
    result_events = tuple(
        event
        for event in attempt.events
        if event.event_type is EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND
        and event.generation == generation
    )
    if len(result_events) != 1 or result_events[0].result_artifact is None:
        raise QuerySemanticValidationError(
            "Expected one exact Search result event for semantic validation"
        )
    search_event = result_events[0]
    search_relative = Path(str(search_event.result_artifact["relative_path"]))
    if (
        search_event.operation_kind is None
        or search_event.operation_kind.value != "SEARCH"
        or search_relative.name != "evidence_manifest.json"
    ):
        raise QuerySemanticValidationError("Search result event is not a valid semantic source")
    search_id = search_relative.parent.name
    artifacts = EvidenceArtifactStore(root)
    search = artifacts.load_evidence_manifest(
        task_id=task_id,
        manifest_id=search_id,
    )
    search_reference = asdict(artifacts.evidence_manifest_reference(search))
    provenance = search.execution_provenance
    if (
        search_reference != search_event.result_artifact
        or search.query != candidate.query
        or search.query != release.release.question_bound_pubmed_search_request.get("query")
        or provenance is None
        or provenance.schema_version != "2.0.0"
        or provenance.evidence_network_attempt_id != attempt_id
        or provenance.generation != generation
        or provenance.evidence_entry_bundle_id != entry.evidence_entry_bundle_id
        or provenance.evidence_network_decision_id != context.decision_id
        or provenance.evidence_execution_release_sha256 != context.execution_release_sha256
    ):
        raise QuerySemanticValidationError(
            "Persisted Search differs from the exact semantic authority"
        )
    raw_search_references = tuple(
        reference
        for reference in search.raw_response_artifacts
        if reference.artifact_type == "ncbi_esearch_response"
    )
    if len(raw_search_references) != 1 or raw_search_references[0].media_type != "application/json":
        raise QuerySemanticValidationError(
            "Search manifest must bind exactly one JSON ESearch Artifact"
        )
    raw_reference = raw_search_references[0]
    try:
        raw_payload = json.loads(artifacts.read_verified_artifact(raw_reference))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise QuerySemanticValidationError("Raw ESearch Artifact is not valid JSON") from error
    if not isinstance(raw_payload, dict):
        raise QuerySemanticValidationError("Raw ESearch Artifact must contain an object")
    contract = compile_query_semantic_contract(
        candidate.query,
        validation_mode=mode,
    )
    if mode is QuerySemanticValidationMode.PROSPECTIVE_GATE and (
        release.release.query_semantic_contract != contract.to_dict()
    ):
        raise QuerySemanticValidationError(
            "Released query semantic contract differs from the current compiler"
        )
    diagnostics = extract_pubmed_query_diagnostics(
        raw_payload,
        raw_esearch_artifact=asdict(raw_reference),
    )
    report = build_query_semantic_validation_report(
        contract=contract,
        diagnostics=diagnostics,
        task_id=task_id,
        attempt_id=attempt_id,
        generation=generation,
        candidate_id=candidate.candidate_id,
        candidate_sha256=candidate.candidate_sha256,
        decision_id=context.decision_id,
        decision_artifact=context.decision_artifact,
        execution_release_id=release.release.release_id,
        execution_release_sha256=release.release.release_sha256,
        execution_release_artifact=release.release_artifact,
        search_manifest_id=search.manifest_id,
        search_manifest_query_translation=search.query_translation,
        search_manifest_artifact=search_reference,
        evaluated_at_utc=search_event.occurred_at_utc,
    )
    return QuerySemanticValidationStore(root).persist(report)


class QuerySemanticValidationStore:
    """Persist one exact immutable semantic report per content-derived identity."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def persist(
        self,
        report: QuerySemanticValidationReport,
    ) -> QuerySemanticValidationBundle:
        _validate_report(report)
        collection = self._root / report.task_id / "query_semantic_validations"
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=QuerySemanticValidationError,
            invalid_directory_message="Query semantic validation directory is unsafe",
            create=True,
        )
        with FileLock(
            collection / ".validations.lock",
            error_type=QuerySemanticValidationError,
            invalid_lock_message="Query semantic validation lock is unsafe",
        ):
            target = collection / report.validation_id
            if target.exists():
                existing = self._load_unlocked(report.task_id, report.validation_id)
                if existing.report != report:
                    raise QuerySemanticValidationError(
                        "Query semantic validation ID collided with different content"
                    )
                return existing
            content = _canonical(report.to_dict())
            _reject_credentials(content)
            reference = artifact_reference(
                artifact_type="query_semantic_validation_report",
                relative_path=(
                    Path(report.task_id)
                    / "query_semantic_validations"
                    / report.validation_id
                    / _VALIDATION_FILE
                ).as_posix(),
                content=content,
            )
            index = _artifact_index(report, reference)
            _validate_schema(
                report.to_dict(),
                self._schemas / "query_semantic_validation_report.schema.json",
            )
            _validate_schema(
                report.contract,
                self._schemas / "query_semantic_contract.schema.json",
            )
            _validate_schema(
                report.diagnostics,
                self._schemas / "pubmed_query_diagnostics.schema.json",
            )
            pending = Path(tempfile.mkdtemp(prefix=".pending-query-semantic-", dir=collection))
            pending.chmod(0o700)
            try:
                write_private(pending / _VALIDATION_FILE, content)
                write_private(pending / _INDEX_FILE, _canonical(index))
                fsync_directory(pending)
                os.rename(pending, target)
                fsync_directory(collection)
            except BaseException:
                if pending.exists():
                    shutil.rmtree(pending)
                raise
            return self._load_unlocked(report.task_id, report.validation_id)

    def load(
        self,
        *,
        task_id: str,
        validation_id: str,
    ) -> QuerySemanticValidationBundle:
        _path_identity(task_id, validation_id)
        collection = self._root / task_id / "query_semantic_validations"
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=QuerySemanticValidationError,
            invalid_directory_message="Query semantic validation directory is unsafe",
            create=False,
        )
        with FileLock(
            collection / ".validations.lock",
            error_type=QuerySemanticValidationError,
            invalid_lock_message="Query semantic validation lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(task_id, validation_id)

    def find_for_search(
        self,
        *,
        task_id: str,
        attempt_id: str,
        generation: int,
        search_manifest_sha256: str,
        prospective_only: bool,
    ) -> QuerySemanticValidationBundle:
        collection = self._root / task_id / "query_semantic_validations"
        if not collection.exists():
            raise QuerySemanticValidationError(
                "Expected exactly one query semantic validation for Search",
                reason_code=QuerySemanticProofFailureCode.REPORT_MISSING.value,
            )
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=QuerySemanticValidationError,
            invalid_directory_message="Query semantic validation directory is unsafe",
            create=False,
        )
        matches: list[QuerySemanticValidationBundle] = []
        for target in sorted(collection.iterdir()):
            if target.name.startswith("."):
                continue
            try:
                bundle = self.load(task_id=task_id, validation_id=target.name)
            except QuerySemanticValidationError as error:
                raise QuerySemanticValidationError(
                    "Query semantic validation report could not be verified",
                    reason_code=(QuerySemanticProofFailureCode.REPORT_TAMPERED.value),
                ) from error
            report = bundle.report
            if (
                report.attempt_id == attempt_id
                and report.generation == generation
                and report.search_manifest_artifact.get("sha256") == search_manifest_sha256
                and (
                    not prospective_only
                    or report.validation_mode is QuerySemanticValidationMode.PROSPECTIVE_GATE
                )
            ):
                matches.append(bundle)
        if not matches:
            raise QuerySemanticValidationError(
                "Expected exactly one query semantic validation for Search",
                reason_code=QuerySemanticProofFailureCode.REPORT_MISSING.value,
            )
        if len(matches) != 1:
            raise QuerySemanticValidationError(
                "Expected exactly one query semantic validation for Search",
                reason_code=QuerySemanticProofFailureCode.SOURCE_DRIFT.value,
            )
        return matches[0]

    def _load_unlocked(
        self,
        task_id: str,
        validation_id: str,
    ) -> QuerySemanticValidationBundle:
        _path_identity(task_id, validation_id)
        target = self._root / task_id / "query_semantic_validations" / validation_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=QuerySemanticValidationError,
            invalid_directory_message="Query semantic validation bundle is unsafe",
            create=False,
        )
        if {item.name for item in target.iterdir()} != {
            _VALIDATION_FILE,
            _INDEX_FILE,
        }:
            raise QuerySemanticValidationError("Query semantic validation file set changed")
        payload, content = _read(target / _VALIDATION_FILE)
        index, index_content = _read(target / _INDEX_FILE)
        _validate_schema(
            payload,
            self._schemas / "query_semantic_validation_report.schema.json",
        )
        _validate_schema(
            dict(payload.get("contract", {})),
            self._schemas / "query_semantic_contract.schema.json",
        )
        _validate_schema(
            dict(payload.get("diagnostics", {})),
            self._schemas / "pubmed_query_diagnostics.schema.json",
        )
        report = _report_from_dict(payload)
        _validate_report(report)
        if report.task_id != task_id or report.validation_id != validation_id:
            raise QuerySemanticValidationError("Query semantic validation path identity drifted")
        reference = artifact_reference(
            artifact_type="query_semantic_validation_report",
            relative_path=(
                Path(task_id) / "query_semantic_validations" / validation_id / _VALIDATION_FILE
            ).as_posix(),
            content=content,
        )
        if index != _artifact_index(report, reference):
            raise QuerySemanticValidationError("Query semantic validation index drifted")
        return QuerySemanticValidationBundle(
            report=report,
            report_artifact=reference,
            artifact_index=index,
            artifact_index_artifact=artifact_reference(
                artifact_type="query_semantic_validation_artifact_index",
                relative_path=(
                    Path(task_id) / "query_semantic_validations" / validation_id / _INDEX_FILE
                ).as_posix(),
                content=index_content,
            ),
        )


def require_prospective_query_semantic_pass(
    *,
    runs_root: Path,
    search: Any,
) -> QuerySemanticValidationBundle:
    """Return one deep-bound prospective PASS proof or fail closed."""

    from pca_research_agent.evidence.artifacts import (
        EvidenceArtifactError,
        EvidenceArtifactStore,
    )
    from pca_research_agent.evidence.entry_store import (
        EvidenceEntryBundleStore,
        EvidenceEntryBundleStoreError,
    )
    from pca_research_agent.evidence.network_attempt import (
        EvidenceNetworkAttemptError,
        EvidenceNetworkAttemptStore,
    )
    from pca_research_agent.evidence.network_release import (
        EvidenceNetworkReleaseError,
        EvidenceNetworkReleaseStore,
    )

    provenance = search.execution_provenance
    if (
        search.schema_version != "3.0.0"
        or provenance is None
        or provenance.schema_version != "2.0.0"
        or provenance.evidence_network_attempt_id is None
        or provenance.generation is None
    ):
        raise QuerySemanticValidationError(
            "Coordinator-managed Search lacks M4h provenance",
            reason_code=QuerySemanticProofFailureCode.SOURCE_DRIFT.value,
        )
    root = runs_root.expanduser().resolve()
    artifacts = EvidenceArtifactStore(root)
    search_reference = asdict(artifacts.evidence_manifest_reference(search))
    bundle = QuerySemanticValidationStore(root).find_for_search(
        task_id=search.task_id,
        attempt_id=provenance.evidence_network_attempt_id,
        generation=provenance.generation,
        search_manifest_sha256=str(search_reference["sha256"]),
        prospective_only=True,
    )
    report = bundle.report
    try:
        attempt = EvidenceNetworkAttemptStore(root).load(
            task_id=search.task_id,
            attempt_id=provenance.evidence_network_attempt_id,
        )
        release = EvidenceNetworkReleaseStore(root).load(
            task_id=search.task_id,
            release_id=attempt.context.execution_release_id,
        )
        entry = EvidenceEntryBundleStore(root).load(
            task_id=search.task_id,
            evidence_entry_bundle_id=attempt.context.evidence_entry_bundle_id,
        )
    except (
        EvidenceEntryBundleStoreError,
        EvidenceNetworkAttemptError,
        EvidenceNetworkReleaseError,
    ) as error:
        raise QuerySemanticValidationError(
            "Query semantic authority Artifact could not be verified",
            reason_code=QuerySemanticProofFailureCode.REPORT_TAMPERED.value,
        ) from error
    raw_references = tuple(
        reference
        for reference in search.raw_response_artifacts
        if reference.artifact_type == "ncbi_esearch_response"
    )
    if len(raw_references) != 1:
        raise QuerySemanticValidationError(
            "Coordinator-managed Search lacks one ESearch Artifact",
            reason_code=QuerySemanticProofFailureCode.SOURCE_DRIFT.value,
        )
    try:
        raw_payload = json.loads(artifacts.read_verified_artifact(raw_references[0]))
    except (
        EvidenceArtifactError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as error:
        raise QuerySemanticValidationError(
            "Coordinator-managed ESearch Artifact is invalid JSON",
            reason_code=QuerySemanticProofFailureCode.REPORT_TAMPERED.value,
        ) from error
    if not isinstance(raw_payload, dict):
        raise QuerySemanticValidationError(
            "Coordinator-managed ESearch Artifact is not an object",
            reason_code=QuerySemanticProofFailureCode.REPORT_TAMPERED.value,
        )
    current_diagnostics = extract_pubmed_query_diagnostics(
        raw_payload,
        raw_esearch_artifact=asdict(raw_references[0]),
    )
    if (
        report.status is not QuerySemanticValidationStatus.PASS
        or not report.can_proceed_to_citation_verification
        or not report.can_support_managed_relevance_entry
    ):
        raise QuerySemanticValidationError(
            "Query semantic report is not a prospective PASS",
            reason_code=QuerySemanticProofFailureCode.REPORT_NOT_PASS.value,
        )
    if (
        report.validation_mode is not QuerySemanticValidationMode.PROSPECTIVE_GATE
        or report.task_id != search.task_id
        or report.attempt_id != attempt.context.attempt_id
        or report.generation != provenance.generation
        or report.search_manifest_id != search.manifest_id
        or report.search_manifest_artifact != search_reference
        or report.raw_esearch_artifact != asdict(raw_references[0])
        or report.diagnostics != current_diagnostics.to_dict()
        or report.approved_query != search.query
        or report.candidate_id != entry.candidate.candidate_id
        or report.candidate_sha256 != entry.candidate.candidate_sha256
        or report.decision_id != attempt.context.decision_id
        or report.decision_artifact != attempt.context.decision_artifact
        or report.execution_release_id != release.release.release_id
        or report.execution_release_sha256 != release.release.release_sha256
        or report.execution_release_artifact != release.release_artifact
        or report.contract.get("approved_query_sha256")
        != hashlib.sha256(search.query.encode()).hexdigest()
    ):
        raise QuerySemanticValidationError(
            "Query semantic PASS proof differs from current Search authority",
            reason_code=QuerySemanticProofFailureCode.SOURCE_DRIFT.value,
        )
    return bundle


def query_semantic_failure_code(error: QuerySemanticValidationError) -> str:
    """Return one closed audit code for a managed proof lookup failure."""

    return error.reason_code or QuerySemanticProofFailureCode.REPORT_TAMPERED.value


def _tokenize(query: str) -> tuple[_Token, ...]:
    tokens: list[_Token] = []
    index = 0
    length = len(query)
    while index < length:
        if query[index].isspace():
            index += 1
            continue
        if query[index] == "(":
            tokens.append(_Token(_TokenKind.LPAREN, "("))
            index += 1
            continue
        if query[index] == ")":
            tokens.append(_Token(_TokenKind.RPAREN, ")"))
            index += 1
            continue
        operator = re.match(r"(?i)(AND|OR|NOT)\b", query[index:])
        if operator:
            tokens.append(_Token(_TokenKind.OPERATOR, operator.group(1).upper()))
            index += operator.end()
            continue
        quoted = query[index] == '"'
        if quoted:
            closing = query.find('"', index + 1)
            if closing < 0:
                raise ValueError("unclosed quoted term")
            term = query[index + 1 : closing].strip()
            index = closing + 1
        else:
            field_start = query.find("[", index)
            if field_start < 0:
                raise ValueError("query term lacks explicit field")
            term = query[index:field_start].strip()
            index = field_start
        if (
            not term
            or _UNSUPPORTED_TERM_CHARS.search(term)
            or "(" in term
            or ")" in term
            or re.search(r"(?i)\b(?:AND|OR|NOT)\b", term)
        ):
            raise ValueError("unsupported query term")
        while index < length and query[index].isspace():
            index += 1
        if index >= length or query[index] != "[":
            raise ValueError("query term lacks explicit field")
        field_end = query.find("]", index + 1)
        if field_end < 0:
            raise ValueError("unclosed query field")
        field_raw = query[index + 1 : field_end].strip().lower()
        field = _FIELD_ALIASES.get(field_raw)
        if field is None:
            raise ValueError("unsupported query field")
        tokens.append(_Token(_TokenKind.LEAF, (term, quoted, field)))
        index = field_end + 1
    return tuple(tokens)


def _combine_left_to_right(
    left: QueryNode,
    operator: str,
    right: QueryNode,
) -> QueryNode:
    if operator in {"AND", "OR"} and left.kind == operator:
        return QueryNode(kind=operator, children=(*left.children, right))
    return QueryNode(kind=operator, children=(left, right))


def _with_paths(node: QueryNode) -> QueryNode:
    counter = 0

    def visit(current: QueryNode, path: str) -> QueryNode:
        nonlocal counter
        if current.kind == "LEAF":
            if current.leaf is None:
                raise ValueError("query leaf is absent")
            counter += 1
            return QueryNode(
                kind="LEAF",
                leaf=QueryLeaf(
                    leaf_id=f"leaf_{counter:03d}",
                    term=current.leaf.term,
                    quoted=current.leaf.quoted,
                    field=current.leaf.field,
                    boolean_path=path,
                ),
            )
        return QueryNode(
            kind=current.kind,
            children=tuple(
                visit(child, f"{path}/{current.kind}[{index}]")
                for index, child in enumerate(current.children)
            ),
        )

    return visit(node, "ROOT")


def _leaves(node: QueryNode | None) -> tuple[QueryLeaf, ...]:
    if node is None:
        return ()
    if node.kind == "LEAF":
        return (node.leaf,) if node.leaf is not None else ()
    return tuple(leaf for child in node.children for leaf in _leaves(child))


def _node_from_dict(payload: Mapping[str, Any]) -> QueryNode:
    kind = str(payload["kind"])
    if kind == "LEAF":
        leaf = dict(payload["leaf"])
        return QueryNode(kind="LEAF", leaf=QueryLeaf(**leaf))
    return QueryNode(
        kind=kind,
        children=tuple(_node_from_dict(item) for item in payload["children"]),
    )


def _ascii_case_comparison_tree(node: QueryNode) -> QueryNode:
    """Normalize ASCII letters in term values only, never operators or raw evidence.

    PubMed terms are case-insensitive (https://pubmed.ncbi.nlm.nih.gov/help/).
    Deliberately avoid Unicode casefold equivalences not established by this rule.
    EXACT_V1 remains the default so historical receipts replay byte-for-byte.
    """
    if node.kind == "LEAF":
        if node.leaf is None:
            raise QuerySemanticValidationError("Semantic AST leaf is missing")
        term = node.leaf.term.translate(str.maketrans(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz",
        ))
        return replace(node, leaf=replace(node.leaf, term=term))
    return replace(node, children=tuple(_ascii_case_comparison_tree(c) for c in node.children))


def _leaf_signature(leaf: QueryLeaf, *, ignore_quote: bool = False) -> tuple[Any, ...]:
    return (
        leaf.term,
        leaf.field,
        None if ignore_quote else leaf.quoted,
    )


def _compare_leaves(
    approved: QueryNode,
    observed: QueryNode,
) -> tuple[dict[str, str], ...]:
    unmatched = list(_leaves(observed))
    results: list[dict[str, str]] = []
    for leaf in _leaves(approved):
        result = "DROPPED"
        exact = next(
            (
                item
                for item in unmatched
                if item.boolean_path == leaf.boolean_path
                and _leaf_signature(item) == _leaf_signature(leaf)
            ),
            None,
        )
        if exact is not None:
            result = "PRESERVED"
            unmatched.remove(exact)
        else:
            same_position_quote_change = next(
                (
                    item
                    for item in unmatched
                    if item.boolean_path == leaf.boolean_path
                    and _leaf_signature(item, ignore_quote=True)
                    == _leaf_signature(leaf, ignore_quote=True)
                ),
                None,
            )
            if same_position_quote_change is not None:
                result = _quote_change_result(
                    approved=leaf,
                    observed=same_position_quote_change,
                )
                unmatched.remove(same_position_quote_change)
            else:
                moved = next(
                    (item for item in unmatched if _leaf_signature(item) == _leaf_signature(leaf)),
                    None,
                )
                if moved is not None:
                    result = "CHANGED_BOOLEAN_POSITION"
                    unmatched.remove(moved)
                    results.append({"leaf_id": leaf.leaf_id, "result": result})
                    continue
                moved_quote_change = next(
                    (
                        item
                        for item in unmatched
                        if _leaf_signature(item, ignore_quote=True)
                        == _leaf_signature(leaf, ignore_quote=True)
                    ),
                    None,
                )
                if moved_quote_change is not None:
                    result = (
                        _quote_change_result(
                            approved=leaf,
                            observed=moved_quote_change,
                        )
                        if " " in leaf.term
                        else "CHANGED_BOOLEAN_POSITION"
                    )
                    unmatched.remove(moved_quote_change)
        results.append({"leaf_id": leaf.leaf_id, "result": result})
    return tuple(results)


def _quote_change_result(
    *,
    approved: QueryLeaf,
    observed: QueryLeaf,
) -> str:
    if " " not in approved.term:
        return "PRESERVED_SINGLE_TOKEN_QUOTE_NORMALIZATION"
    if not approved.quoted and observed.quoted:
        return "CHANGED_UNQUOTED_MULTIWORD_TO_QUOTED"
    return "CHANGED_QUOTE_MODE"


def _semantic_ast(node: QueryNode) -> Any:
    if node.kind == "LEAF":
        if node.leaf is None:
            raise QuerySemanticValidationError("Semantic AST leaf is missing")
        normalized_quote = node.leaf.quoted if " " in node.leaf.term else None
        return (
            "LEAF",
            node.leaf.term,
            node.leaf.field,
            normalized_quote,
        )
    return (node.kind, tuple(_semantic_ast(child) for child in node.children))


def _branch_count(node: QueryNode) -> int:
    if node.kind == "LEAF":
        return 0
    return 1 + sum(_branch_count(child) for child in node.children)


def _diagnostic_strings(value: Any) -> tuple[tuple[str, ...], bool]:
    if value is None:
        return (), False
    if not isinstance(value, list):
        return (), True
    return tuple(str(item) for item in value), False


def _report_from_dict(payload: dict[str, Any]) -> QuerySemanticValidationReport:
    try:
        report = QuerySemanticValidationReport(
            **{
                **payload,
                "validation_mode": QuerySemanticValidationMode(payload["validation_mode"]),
                "leaf_results": tuple(dict(item) for item in payload["leaf_results"]),
                "status": QuerySemanticValidationStatus(payload["status"]),
                "reason_codes": tuple(str(item) for item in payload["reason_codes"]),
            }
        )
    except (KeyError, TypeError, ValueError) as error:
        raise QuerySemanticValidationError("Malformed query semantic validation report") from error
    if set(payload) != set(report.to_dict()):
        raise QuerySemanticValidationError("Query semantic validation report fields changed")
    return report


def _validate_report(report: QuerySemanticValidationReport) -> None:
    _validate_identity(report.task_id, report.attempt_id, report.generation)
    _path_identity(report.task_id, report.validation_id)
    payload = report.to_dict()
    observed = payload.pop("validation_sha256")
    if _payload_sha(payload) != observed:
        raise QuerySemanticValidationError("Query semantic validation report identity drifted")
    identity = {
        "validation_mode": report.validation_mode.value,
        "task_id": report.task_id,
        "attempt_id": report.attempt_id,
        "generation": report.generation,
        "contract_sha256": str(report.contract["contract_sha256"]),
        "search_manifest_sha256": str(report.search_manifest_artifact["sha256"]),
        "raw_esearch_artifact_sha256": str(report.raw_esearch_artifact["sha256"]),
    }
    if report.validation_id != ("query_semantic_validation_" + _payload_sha(identity)[:16]):
        raise QuerySemanticValidationError("Query semantic validation ID drifted")
    can_proceed = (
        report.validation_mode is QuerySemanticValidationMode.PROSPECTIVE_GATE
        and report.status is QuerySemanticValidationStatus.PASS
    )
    if (
        report.can_proceed_to_citation_verification is not can_proceed
        or report.can_support_managed_relevance_entry is not can_proceed
    ):
        raise QuerySemanticValidationError("Query semantic validation authority is inconsistent")


def _artifact_index(
    report: QuerySemanticValidationReport,
    reference: dict[str, Any],
) -> dict[str, Any]:
    identity = {
        "task_id": report.task_id,
        "validation_id": report.validation_id,
        "report_artifact": reference,
    }
    return {
        "schema_version": "0.1.0",
        "artifact_index_id": ("query_semantic_validation_index_" + _payload_sha(identity)[:16]),
        **identity,
        "files": [reference],
    }


def _path_identity(task_id: str, validation_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _VALIDATION_ID.fullmatch(validation_id):
        raise QuerySemanticValidationError("Invalid query semantic validation path identity")


def _validate_identity(task_id: str, attempt_id: str, generation: int) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _ATTEMPT_ID.fullmatch(attempt_id) or generation < 1:
        raise QuerySemanticValidationError("Invalid query semantic validation source identity")


def _payload_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=QuerySemanticValidationError,
        error_message="Query semantic validation JSON cannot be canonicalized",
    )


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=QuerySemanticValidationError,
        invalid_json_message="Query semantic validation is invalid JSON",
        sensitive_field_message="Query semantic validation contains a credential field",
        nesting_message="Query semantic validation nesting is unsafe",
    )


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise OSError
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise QuerySemanticValidationError(
            "Query semantic validation Artifact is unsafe"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise QuerySemanticValidationError(
            "Query semantic validation Artifact is not canonical JSON"
        )
    _reject_credentials(content)
    return payload, content


def _validate_schema(payload: dict[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise QuerySemanticValidationError(
            f"Query semantic validation failed Schema validation: {path.name}"
        ) from error
