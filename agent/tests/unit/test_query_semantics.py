from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationError,
    QuerySemanticValidationMode,
    QuerySemanticValidationStatus,
    QuerySemanticValidationStore,
    build_query_semantic_validation_report,
    compile_query_semantic_contract,
    extract_pubmed_query_diagnostics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "nepc-query-semantic-test"
ATTEMPT_ID = "evidence_network_attempt_1111111111111111"

NEPC_QUERY = (
    '("neuroendocrine prostate cancer"[Title/Abstract] OR NEPC[Title/Abstract]) '
    'AND ("prostate neoplasms"[MeSH Terms] OR '
    "prostate cancer[Title/Abstract])"
)
NEPC_TRANSLATION = (
    '("neuroendocrine prostate cancer"[Title/Abstract] OR '
    '"NEPC"[Title/Abstract]) AND "prostate cancer"[Title/Abstract]'
)
NEPC_REASONS = (
    "BOOLEAN_TOPOLOGY_CHANGED",
    "QUERY_CONTRACT_UNSUPPORTED",
    "QUOTED_PHRASE_NOT_FOUND",
    "REQUIRED_BOOLEAN_BRANCH_DROPPED",
    "REQUIRED_QUERY_LEAF_CHANGED",
    "REQUIRED_QUERY_LEAF_DROPPED",
    "UNQUOTED_MULTIWORD_TERM",
)


def _artifact(artifact_type: str, name: str, char: str) -> dict[str, object]:
    return {
        "artifact_type": artifact_type,
        "relative_path": f"{TASK_ID}/{name}",
        "sha256": char * 64,
        "byte_size": 100,
        "media_type": "application/json",
    }


def _raw(
    translation: str,
    *,
    quoted_phrases_not_found: list[str] | None = None,
) -> dict:
    return {
        "header": {"type": "esearch", "version": "0.3"},
        "esearchresult": {
            "count": "884",
            "retmax": "100",
            "idlist": ["111"],
            "querytranslation": translation,
            "warninglist": {
                "outputmessages": [],
                "phrasesignored": [],
                "quotedphrasesnotfound": quoted_phrases_not_found or [],
            },
        },
    }


def _report(
    *,
    query: str,
    translation: str,
    mode: QuerySemanticValidationMode,
    quoted_phrases_not_found: list[str] | None = None,
):
    contract = compile_query_semantic_contract(query, validation_mode=mode)
    raw_artifact = _artifact("ncbi_esearch_response", "raw/esearch.json", "a")
    diagnostics = extract_pubmed_query_diagnostics(
        _raw(
            translation,
            quoted_phrases_not_found=quoted_phrases_not_found,
        ),
        raw_esearch_artifact=raw_artifact,
    )
    return build_query_semantic_validation_report(
        contract=contract,
        diagnostics=diagnostics,
        task_id=TASK_ID,
        attempt_id=ATTEMPT_ID,
        generation=1,
        candidate_id="evidence_entry_candidate_2222222222222222",
        candidate_sha256="2" * 64,
        decision_id="evidence_network_decision_3333333333333333",
        decision_artifact=_artifact(
            "evidence_network_researcher_decision",
            "decision.json",
            "3",
        ),
        execution_release_id="evidence_network_release_4444444444444444",
        execution_release_sha256="4" * 64,
        execution_release_artifact=_artifact(
            "evidence_network_execution_release",
            "release.json",
            "4",
        ),
        search_manifest_id="evidence_5555555555555555",
        search_manifest_query_translation=translation,
        search_manifest_artifact=_artifact(
            "evidence_search_manifest",
            "evidence_manifest.json",
            "5",
        ),
        evaluated_at_utc="2026-08-13T16:13:58+00:00",
    )


def test_nepc_retrospective_audit_has_exact_closed_result() -> None:
    report = _report(
        query=NEPC_QUERY,
        translation=NEPC_TRANSLATION,
        mode=QuerySemanticValidationMode.RETROSPECTIVE_AUDIT,
        quoted_phrases_not_found=['"prostate neoplasms"[MeSH Terms]'],
    )

    assert report.status is QuerySemanticValidationStatus.BLOCKED
    assert report.reason_codes == NEPC_REASONS
    assert report.leaf_results == (
        {"leaf_id": "leaf_001", "result": "PRESERVED"},
        {
            "leaf_id": "leaf_002",
            "result": "PRESERVED_SINGLE_TOKEN_QUOTE_NORMALIZATION",
        },
        {"leaf_id": "leaf_003", "result": "DROPPED"},
        {
            "leaf_id": "leaf_004",
            "result": "CHANGED_UNQUOTED_MULTIWORD_TO_QUOTED",
        },
    )
    assert report.boolean_topology_result == "CHANGED"
    assert report.can_proceed_to_citation_verification is False
    assert report.can_support_managed_relevance_entry is False


def test_clean_prospective_query_passes_only_bounded_normalization() -> None:
    query = (
        '("neuroendocrine prostate cancer"[Title/Abstract] OR '
        'NEPC[Title/Abstract]) AND '
        '("prostatic neoplasms"[MeSH Terms] OR '
        '"prostate cancer"[Title/Abstract])'
    )
    translation = (
        '("neuroendocrine prostate cancer"[Title/Abstract] OR '
        '"NEPC"[Title/Abstract]) AND '
        '("prostatic neoplasms"[MeSH Terms] OR '
        '"prostate cancer"[Title/Abstract])'
    )
    report = _report(
        query=query,
        translation=translation,
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )

    assert report.status is QuerySemanticValidationStatus.PASS
    assert report.reason_codes == ()
    assert report.boolean_topology_result == "PRESERVED"
    assert report.can_proceed_to_citation_verification is True
    assert report.can_support_managed_relevance_entry is True


def test_boolean_operator_change_is_blocked() -> None:
    query = (
        '"prostatic neoplasms"[MeSH Terms] OR '
        '"prostate cancer"[Title/Abstract]'
    )
    translation = (
        '"prostatic neoplasms"[MeSH Terms] AND '
        '"prostate cancer"[Title/Abstract]'
    )
    report = _report(
        query=query,
        translation=translation,
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )

    assert report.status is QuerySemanticValidationStatus.BLOCKED
    assert "BOOLEAN_TOPOLOGY_CHANGED" in report.reason_codes
    assert "REQUIRED_BOOLEAN_BRANCH_DROPPED" not in report.reason_codes


def test_same_shape_leaf_permutation_is_not_semantically_equal() -> None:
    query = (
        '(A[Title/Abstract] OR B[Title/Abstract]) AND '
        '(C[Title/Abstract] OR D[Title/Abstract])'
    )
    translation = (
        '(A[Title/Abstract] OR C[Title/Abstract]) AND '
        '(B[Title/Abstract] OR D[Title/Abstract])'
    )
    report = _report(
        query=query,
        translation=translation,
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )

    assert report.status is QuerySemanticValidationStatus.BLOCKED
    assert "BOOLEAN_TOPOLOGY_CHANGED" in report.reason_codes
    assert "REQUIRED_QUERY_LEAF_CHANGED" in report.reason_codes
    assert any(
        item["result"] == "CHANGED_BOOLEAN_POSITION"
        for item in report.leaf_results
    )


def test_pubmed_left_to_right_precedence_detects_flattened_group_change() -> None:
    query = (
        '"NEPC"[Title/Abstract] OR '
        '("prostate cancer"[Title/Abstract] AND '
        '"neuroendocrine"[Title/Abstract])'
    )
    translation = (
        '"NEPC"[Title/Abstract] OR '
        '"prostate cancer"[Title/Abstract] AND '
        '"neuroendocrine"[Title/Abstract]'
    )
    report = _report(
        query=query,
        translation=translation,
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )

    assert report.status is QuerySemanticValidationStatus.BLOCKED
    assert "BOOLEAN_TOPOLOGY_CHANGED" in report.reason_codes


def test_pubmed_infix_not_is_compared_as_a_binary_operator() -> None:
    equivalent = _report(
        query='A[Title/Abstract] NOT B[Title/Abstract]',
        translation='A[Title/Abstract] NOT B[Title/Abstract]',
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )
    moved = _report(
        query='A[Title/Abstract] NOT B[Title/Abstract]',
        translation='B[Title/Abstract] NOT A[Title/Abstract]',
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )

    assert equivalent.status is QuerySemanticValidationStatus.PASS
    assert moved.status is QuerySemanticValidationStatus.BLOCKED
    assert "BOOLEAN_TOPOLOGY_CHANGED" in moved.reason_codes


def test_term_case_change_is_not_an_approved_normalization() -> None:
    report = _report(
        query="NEPC[Title/Abstract]",
        translation="nepc[Title/Abstract]",
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )

    assert report.status is QuerySemanticValidationStatus.BLOCKED
    assert report.leaf_results == ({"leaf_id": "leaf_001", "result": "DROPPED"},)


@pytest.mark.parametrize(
    "query",
    [
        "prostate cancer[Title/Abstract]",
        "prostate*[Title/Abstract]",
        "prostate cancer",
        '"prostate cancer"[Unknown Field]',
        '("prostate cancer"[Title/Abstract]',
        '(A[Title/Abstract] OR b) AND c[Title/Abstract]',
    ],
)
def test_unsupported_prospective_queries_never_compile_to_supported(
    query: str,
) -> None:
    contract = compile_query_semantic_contract(
        query,
        validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )
    assert contract.compile_status != "SUPPORTED"
    assert contract.reason_codes


def test_missing_and_empty_translation_are_distinct() -> None:
    artifact = _artifact("ncbi_esearch_response", "raw/esearch.json", "a")
    missing = _raw("")
    del missing["esearchresult"]["querytranslation"]
    missing_diagnostics = extract_pubmed_query_diagnostics(
        missing,
        raw_esearch_artifact=artifact,
    )
    empty_diagnostics = extract_pubmed_query_diagnostics(
        _raw(""),
        raw_esearch_artifact=artifact,
    )
    contract = compile_query_semantic_contract(
        '"prostate cancer"[Title/Abstract]',
        validation_mode=QuerySemanticValidationMode.RETROSPECTIVE_AUDIT,
    )
    common = {
        "contract": contract,
        "task_id": TASK_ID,
        "attempt_id": ATTEMPT_ID,
        "generation": 1,
        "candidate_id": "evidence_entry_candidate_2222222222222222",
        "candidate_sha256": "2" * 64,
        "decision_id": "evidence_network_decision_3333333333333333",
        "decision_artifact": _artifact("decision", "decision.json", "3"),
        "execution_release_id": "evidence_network_release_4444444444444444",
        "execution_release_sha256": "4" * 64,
        "execution_release_artifact": _artifact("release", "release.json", "4"),
        "search_manifest_id": "evidence_5555555555555555",
        "search_manifest_query_translation": "",
        "search_manifest_artifact": _artifact("search", "search.json", "5"),
        "evaluated_at_utc": "2026-08-13T16:13:58+00:00",
    }
    missing_report = build_query_semantic_validation_report(
        diagnostics=missing_diagnostics,
        **common,
    )
    empty_report = build_query_semantic_validation_report(
        diagnostics=empty_diagnostics,
        **common,
    )
    assert "QUERY_TRANSLATION_MISSING" in missing_report.reason_codes
    assert "QUERY_TRANSLATION_EMPTY" not in missing_report.reason_codes
    assert "QUERY_TRANSLATION_EMPTY" in empty_report.reason_codes
    assert "QUERY_TRANSLATION_MISSING" not in empty_report.reason_codes


def test_malformed_diagnostics_persist_as_closed_blocked_report() -> None:
    raw_artifact = _artifact("ncbi_esearch_response", "raw/esearch.json", "a")
    diagnostics = extract_pubmed_query_diagnostics(
        {
            "esearchresult": {
                "querytranslation": '"prostate cancer"[Title/Abstract]',
                "warninglist": {"phrasesignored": "not-a-list"},
                "errorlist": "not-an-object",
            }
        },
        raw_esearch_artifact=raw_artifact,
    )
    contract = compile_query_semantic_contract(
        '"prostate cancer"[Title/Abstract]',
        validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )
    report = build_query_semantic_validation_report(
        contract=contract,
        diagnostics=diagnostics,
        task_id=TASK_ID,
        attempt_id=ATTEMPT_ID,
        generation=1,
        candidate_id="evidence_entry_candidate_2222222222222222",
        candidate_sha256="2" * 64,
        decision_id="evidence_network_decision_3333333333333333",
        decision_artifact=_artifact("decision", "decision.json", "3"),
        execution_release_id="evidence_network_release_4444444444444444",
        execution_release_sha256="4" * 64,
        execution_release_artifact=_artifact("release", "release.json", "4"),
        search_manifest_id="evidence_5555555555555555",
        search_manifest_query_translation='"prostate cancer"[Title/Abstract]',
        search_manifest_artifact=_artifact("search", "search.json", "5"),
        evaluated_at_utc="2026-08-13T16:13:58+00:00",
    )
    assert report.status is QuerySemanticValidationStatus.BLOCKED
    assert report.reason_codes == (
        "NCBI_DIAGNOSTIC_LIST_MALFORMED",
        "NCBI_ERRORLIST_MALFORMED",
    )


def test_omitted_empty_warning_and_error_objects_are_not_malformed() -> None:
    diagnostics = extract_pubmed_query_diagnostics(
        {
            "esearchresult": {
                "querytranslation": '"prostate cancer"[Title/Abstract]'
            }
        },
        raw_esearch_artifact=_artifact(
            "ncbi_esearch_response",
            "raw/esearch.json",
            "a",
        ),
    )

    assert diagnostics.reason_codes == ()
    assert diagnostics.phrases_ignored == ()
    assert diagnostics.quoted_phrases_not_found == ()
    assert diagnostics.output_messages == ()


def test_duplicate_ncbi_warning_entries_remain_auditable(tmp_path: Path) -> None:
    report = _report(
        query='"prostate cancer"[Title/Abstract]',
        translation='"prostate cancer"[Title/Abstract]',
        mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        quoted_phrases_not_found=["duplicate", "duplicate"],
    )

    persisted = QuerySemanticValidationStore(tmp_path).persist(report)

    assert persisted.report.status is QuerySemanticValidationStatus.BLOCKED
    assert persisted.report.diagnostics["quoted_phrases_not_found"] == [
        "duplicate",
        "duplicate",
    ]


def test_unknown_diagnostic_key_requires_review_without_string_matching() -> None:
    raw = _raw('"prostate cancer"[Title/Abstract]')
    raw["esearchresult"]["warninglist"]["newserverdiagnostic"] = ["opaque"]
    diagnostics = extract_pubmed_query_diagnostics(
        raw,
        raw_esearch_artifact=_artifact(
            "ncbi_esearch_response",
            "raw/esearch.json",
            "a",
        ),
    )
    contract = compile_query_semantic_contract(
        '"prostate cancer"[Title/Abstract]',
        validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )
    report = build_query_semantic_validation_report(
        contract=contract,
        diagnostics=diagnostics,
        task_id=TASK_ID,
        attempt_id=ATTEMPT_ID,
        generation=1,
        candidate_id="evidence_entry_candidate_2222222222222222",
        candidate_sha256="2" * 64,
        decision_id="evidence_network_decision_3333333333333333",
        decision_artifact=_artifact("decision", "decision.json", "3"),
        execution_release_id="evidence_network_release_4444444444444444",
        execution_release_sha256="4" * 64,
        execution_release_artifact=_artifact("release", "release.json", "4"),
        search_manifest_id="evidence_5555555555555555",
        search_manifest_query_translation=(
            '"prostate cancer"[Title/Abstract]'
        ),
        search_manifest_artifact=_artifact("search", "search.json", "5"),
        evaluated_at_utc="2026-08-13T16:13:58+00:00",
    )

    assert report.status is QuerySemanticValidationStatus.REVIEW_REQUIRED
    assert report.reason_codes == ("NCBI_DIAGNOSTIC_REVIEW_REQUIRED",)


def test_report_schema_store_idempotency_and_collision(tmp_path: Path) -> None:
    report = _report(
        query=NEPC_QUERY,
        translation=NEPC_TRANSLATION,
        mode=QuerySemanticValidationMode.RETROSPECTIVE_AUDIT,
        quoted_phrases_not_found=['"prostate neoplasms"[MeSH Terms]'],
    )
    schema = json.loads(
        (PROJECT_ROOT / "schemas/query_semantic_validation_report.schema.json").read_text()
    )
    Draft202012Validator(schema).validate(report.to_dict())
    store = QuerySemanticValidationStore(tmp_path)
    first = store.persist(report)
    second = store.persist(report)
    assert first == second
    assert store.load(task_id=TASK_ID, validation_id=report.validation_id) == first
    found = store.find_for_search(
        task_id=TASK_ID,
        attempt_id=ATTEMPT_ID,
        generation=1,
        search_manifest_sha256="5" * 64,
        prospective_only=False,
    )
    assert found == first
    with pytest.raises(
        QuerySemanticValidationError,
        match="exactly one",
    ) as missing:
        store.find_for_search(
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            generation=1,
            search_manifest_sha256="5" * 64,
            prospective_only=True,
        )
    assert missing.value.reason_code == "QUERY_SEMANTIC_REPORT_MISSING"

    forged = replace(
        report,
        evaluated_at_utc="2026-08-13T16:13:59+00:00",
    )
    with pytest.raises(QuerySemanticValidationError, match="identity drifted"):
        store.persist(forged)


def test_store_rejects_tampered_report_bytes(tmp_path: Path) -> None:
    report = _report(
        query=NEPC_QUERY,
        translation=NEPC_TRANSLATION,
        mode=QuerySemanticValidationMode.RETROSPECTIVE_AUDIT,
        quoted_phrases_not_found=['"prostate neoplasms"[MeSH Terms]'],
    )
    bundle = QuerySemanticValidationStore(tmp_path).persist(report)
    report_path = tmp_path / str(bundle.report_artifact["relative_path"])
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["status"] = "PASS"
    report_path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )

    with pytest.raises(QuerySemanticValidationError):
        QuerySemanticValidationStore(tmp_path).load(
            task_id=TASK_ID,
            validation_id=report.validation_id,
        )
    with pytest.raises(QuerySemanticValidationError) as tampered:
        QuerySemanticValidationStore(tmp_path).find_for_search(
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            generation=1,
            search_manifest_sha256="5" * 64,
            prospective_only=False,
        )
    assert tampered.value.reason_code == "QUERY_SEMANTIC_REPORT_TAMPERED"


def test_find_for_search_rejects_competing_reports(tmp_path: Path) -> None:
    first = _report(
        query=NEPC_QUERY,
        translation=NEPC_TRANSLATION,
        mode=QuerySemanticValidationMode.RETROSPECTIVE_AUDIT,
        quoted_phrases_not_found=['"prostate neoplasms"[MeSH Terms]'],
    )
    second = _report(
        query='"prostate cancer"[Title/Abstract]',
        translation=NEPC_TRANSLATION,
        mode=QuerySemanticValidationMode.RETROSPECTIVE_AUDIT,
    )
    store = QuerySemanticValidationStore(tmp_path)
    store.persist(first)
    store.persist(second)

    with pytest.raises(
        QuerySemanticValidationError,
        match="exactly one",
    ) as competing:
        store.find_for_search(
            task_id=TASK_ID,
            attempt_id=ATTEMPT_ID,
            generation=1,
            search_manifest_sha256="5" * 64,
            prospective_only=False,
        )
    assert competing.value.reason_code == "QUERY_SEMANTIC_SOURCE_DRIFT"
