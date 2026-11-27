from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jsonschema

from pca_research_agent.evidence.evidence_appraisal import (
    PubMedEvidenceAppraisalWorkflow,
)
from pca_research_agent.planning.evidence_completion_import import (
    EvidenceCompletionImportCheckError,
    EvidenceCompletionImportCheckStore,
    EvidenceCompletionImportDeterministicChecker,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidenceLaneProjector,
    EvidencePlanStage,
)
from tests.unit.test_evidence_plan_projection import (
    SOURCE_TASK,
    _bound_direction_request,
    _complete_request,
    _tree_snapshot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceCompletionImportCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        shutil.copytree(PROJECT_ROOT / "runs" / SOURCE_TASK, self.root / SOURCE_TASK)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def test_real_relevance_candidate_persists_one_closed_check_idempotently(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        result = checker.prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )

        self.assertEqual(result["status"], "DETERMINISTIC_CHECK_PASSED")
        check = result["completion_import_check"]
        self.assertEqual(check["status"], "PASS")
        self.assertEqual(check["stage"], "RELEVANCE_SCREENING")
        self.assertEqual(check["candidate_snapshot"], candidate)
        self.assertEqual(len(check["checks"]), 10)
        self.assertTrue(check["deterministic_check_completed"])
        self.assertTrue(check["researcher_decision_gate_implemented"])
        self.assertTrue(check["can_request_researcher_decision"])
        self.assertFalse(check["can_materialize_work_node_completion"])
        self.assertFalse(check["work_node_completion_materialized"])
        self.assertFalse(check["releases_dependents"])
        self.assertFalse(check["scientific_claim_truth_assessed"])
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())

        check_id = check["completion_import_check_id"]
        final_directory = (
            self.root / SOURCE_TASK / "completion_import_checks" / check_id
        )
        self.assertEqual(
            {item.name for item in final_directory.iterdir()},
            {"completion_import_deterministic_check.json", "artifact_index.json"},
        )
        snapshot = _tree_snapshot(self.root)
        repeated = checker.prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        self.assertEqual(result, repeated)
        self.assertEqual(snapshot, _tree_snapshot(self.root))
        self.assertEqual(
            checker.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )["check"],
            check,
        )

    def test_exact_bound_relevance_direction_and_appraisal_candidates_all_check(self) -> None:
        request = _bound_appraisal_request(self.root)
        projection = EvidenceLaneProjector(self.root).project(request)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        check_ids: list[str] = []
        for stage, node in zip(
            (
                EvidencePlanStage.RELEVANCE,
                EvidencePlanStage.CLAIM_DIRECTION,
                EvidencePlanStage.APPRAISAL_READINESS,
            ),
            projection["nodes"][2:],
            strict=True,
        ):
            with self.subTest(stage=stage.value):
                candidate = node["completion_import_candidate"]
                self.assertEqual(
                    candidate["candidate_status"],
                    "READY_FOR_DETERMINISTIC_CHECK",
                )
                result = checker.prepare(
                    request=request,
                    stage=stage,
                    completion_import_candidate_id=candidate[
                        "completion_import_candidate_id"
                    ],
                    candidate_sha256=candidate["candidate_sha256"],
                )
                check = result["completion_import_check"]
                check_ids.append(check["completion_import_check_id"])
                self.assertEqual(check["stage"], stage.value)
                self.assertEqual(
                    check["work_unit_binding_id"],
                    node["work_unit_binding"]["work_unit_binding_id"],
                )
                self.assertEqual(
                    check["candidate_snapshot"]["source_terminal"][
                        "terminal_manifest"
                    ]["sha256"],
                    check["candidate_snapshot"]["source_terminal"][
                        "terminal_event_payload_sha256"
                    ],
                )
        self.assertEqual(len(set(check_ids)), 3)
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())

    def test_nonready_or_foreign_candidate_fails_without_writes(self) -> None:
        request = _complete_request()
        projection = EvidenceLaneProjector(self.root).project(request)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        before = _tree_snapshot(self.root)

        search = projection["nodes"][0]["completion_import_candidate"]
        self.assertEqual(search["candidate_status"], "SOURCE_PROVENANCE_NOT_READY")
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "Invalid completion-import candidate identity",
        ):
            checker.prepare(
                request=request,
                stage=EvidencePlanStage.SEARCH,
                completion_import_candidate_id="",
                candidate_sha256="",
            )

        relevance = projection["nodes"][2]["completion_import_candidate"]
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "differs from current Evidence state",
        ):
            checker.prepare(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                completion_import_candidate_id=(
                    "completion_import_candidate_1111111111111111"
                ),
                candidate_sha256="1" * 64,
            )
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "no ready completion-import candidate",
        ):
            checker.prepare(
                request=request,
                stage=EvidencePlanStage.CLAIM_DIRECTION,
                completion_import_candidate_id=relevance[
                    "completion_import_candidate_id"
                ],
                candidate_sha256=relevance["candidate_sha256"],
            )
        self.assertEqual(before, _tree_snapshot(self.root))
        self.assertFalse(
            (self.root / SOURCE_TASK / ".completion_import_checks.lock").exists()
        )

    def test_current_loader_rejects_source_terminal_drift(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        result = checker.prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        check_id = result["completion_import_check"]["completion_import_check_id"]

        manifest_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / str(request.relevance_workflow_id)
            / "final"
            / str(request.relevance_screening_id)
            / "relevance_screening_manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["status"] = "BLOCKED"
        _write_canonical(manifest_path, manifest)
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "Cannot deep-verify",
        ):
            checker.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )

    def test_check_or_index_tampering_fails_closed(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        result = checker.prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        check = result["completion_import_check"]
        check_id = check["completion_import_check_id"]
        final_directory = (
            self.root / SOURCE_TASK / "completion_import_checks" / check_id
        )
        check_path = final_directory / "completion_import_deterministic_check.json"
        index_path = final_directory / "artifact_index.json"
        store = EvidenceCompletionImportCheckStore(self.root)

        changed = json.loads(check_path.read_text(encoding="utf-8"))
        changed["can_materialize_work_node_completion"] = True
        changed_content = _write_canonical(check_path, changed)
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["files"][0]["sha256"] = hashlib.sha256(changed_content).hexdigest()
        index["files"][0]["byte_size"] = len(changed_content)
        _write_canonical(index_path, index)
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "failed schema validation",
        ):
            store.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )

        # Restore the exact immutable bundle, then prove an extra file is rejected.
        _write_canonical(check_path, check)
        _write_canonical(index_path, result["artifact_index"])
        extra = final_directory / "unexpected.json"
        extra.write_text("{}\n", encoding="utf-8")
        extra.chmod(0o600)
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "unexpected file set",
        ):
            store.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )

    def test_schema_and_semantics_reject_nested_or_top_level_authority_forgery(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        result = EvidenceCompletionImportDeterministicChecker(self.root).prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        check = result["completion_import_check"]
        schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "evidence_completion_import_deterministic_check.schema.json"
            ).read_text()
        )
        jsonschema.validate(check, schema)
        for field in (
            "can_request_researcher_decision",
            "can_materialize_work_node_completion",
            "work_node_completion_materialized",
            "releases_dependents",
            "scientific_claim_truth_assessed",
        ):
            with self.subTest(field=field):
                changed = json.loads(json.dumps(check))
                changed[field] = not check[field]
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(changed, schema)

        nested = json.loads(json.dumps(check))
        nested["candidate_snapshot"]["releases_dependents"] = True
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "failed schema validation",
        ):
            EvidenceCompletionImportCheckStore(self.root).validate_check(nested)

    def test_concurrent_same_candidate_writes_one_identical_bundle(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)

        def prepare() -> str:
            result = EvidenceCompletionImportDeterministicChecker(self.root).prepare(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                completion_import_candidate_id=candidate[
                    "completion_import_candidate_id"
                ],
                candidate_sha256=candidate["candidate_sha256"],
            )
            return str(
                result["completion_import_check"]["completion_import_check_id"]
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            check_ids = list(executor.map(lambda _: prepare(), range(16)))
        self.assertEqual(len(set(check_ids)), 1)
        bundles = list(
            (self.root / SOURCE_TASK / "completion_import_checks").glob(
                "completion_import_check_*"
            )
        )
        self.assertEqual(len(bundles), 1)
        self.assertEqual(
            {item.name for item in bundles[0].iterdir()},
            {"completion_import_deterministic_check.json", "artifact_index.json"},
        )

    def test_store_cannot_persist_a_caller_supplied_pass_payload(self) -> None:
        store = EvidenceCompletionImportCheckStore(self.root)
        self.assertFalse(hasattr(store, "persist"))
        self.assertFalse(hasattr(store, "load"))
        request = EvidenceLaneProjectionRequest(
            task_id=SOURCE_TASK,
            research_question_graph_id="rqg_never_executed",
            research_question_node_id="never_executed_node",
        )
        before = _tree_snapshot(self.root)
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "no ready completion-import candidate",
        ):
            store.persist_current(
                request=request,
                stage=EvidencePlanStage.SEARCH,
                completion_import_candidate_id=(
                    "completion_import_candidate_1111111111111111"
                ),
                candidate_sha256="1" * 64,
            )
        self.assertEqual(before, _tree_snapshot(self.root))

    def test_credential_rule_evolution_and_live_environment_do_not_brick_load(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        result = checker.prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        check_id = result["completion_import_check"]["completion_import_check_id"]
        with (
            patch(
                "pca_research_agent.planning.evidence_completion_import.SENSITIVE_FIELD_NAMES",
                frozenset({"future_password_field"}),
            ),
            patch.dict(os.environ, {"NCBI_EMAIL": "PASS"}),
        ):
            loaded = checker.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )
        self.assertEqual(loaded["check"], result["completion_import_check"])

    def test_existing_shared_directory_permissions_are_not_changed(self) -> None:
        task_root = self.root / SOURCE_TASK
        checks_root = task_root / "completion_import_checks"
        checks_root.mkdir(mode=0o750)
        task_root.chmod(0o750)
        checks_root.chmod(0o750)
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        EvidenceCompletionImportDeterministicChecker(self.root).prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        self.assertEqual(task_root.stat().st_mode & 0o777, 0o750)
        self.assertEqual(checks_root.stat().st_mode & 0o777, 0o750)

    def test_cross_process_same_candidate_writes_one_bundle(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        arguments = (
            str(self.root),
            str(candidate["completion_import_candidate_id"]),
            str(candidate["candidate_sha256"]),
        )
        context = multiprocessing.get_context()
        with ProcessPoolExecutor(max_workers=4, mp_context=context) as executor:
            check_ids = list(
                executor.map(
                    _process_prepare_relevance,
                    [arguments] * 8,
                )
            )
        self.assertEqual(len(set(check_ids)), 1)
        bundles = list(
            (self.root / SOURCE_TASK / "completion_import_checks").glob(
                "completion_import_check_*"
            )
        )
        self.assertEqual(len(bundles), 1)

    def test_private_mode_and_static_symlink_substitution_are_rejected(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        result = checker.prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        check_id = result["completion_import_check"]["completion_import_check_id"]
        checks_root = self.root / SOURCE_TASK / "completion_import_checks"
        bundle = checks_root / check_id
        check_path = bundle / "completion_import_deterministic_check.json"
        check_path.chmod(0o644)
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "not private",
        ):
            checker.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )
        check_path.chmod(0o600)

        moved = checks_root.parent / "moved_completion_import_checks"
        checks_root.rename(moved)
        checks_root.symlink_to(moved, target_is_directory=True)
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "contains a symlink",
        ):
            checker.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )

    def test_schema_valid_byte_only_source_change_invalidates_current_check(self) -> None:
        request = _complete_request()
        candidate = _candidate(self.root, request, EvidencePlanStage.RELEVANCE)
        checker = EvidenceCompletionImportDeterministicChecker(self.root)
        result = checker.prepare(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            completion_import_candidate_id=candidate["completion_import_candidate_id"],
            candidate_sha256=candidate["candidate_sha256"],
        )
        check_id = result["completion_import_check"]["completion_import_check_id"]
        manifest_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / str(request.relevance_workflow_id)
            / "final"
            / str(request.relevance_screening_id)
            / "relevance_screening_manifest.json"
        )
        manifest_path.write_bytes(b" " + manifest_path.read_bytes())
        with self.assertRaisesRegex(
            EvidenceCompletionImportCheckError,
            "Cannot deep-verify",
        ):
            checker.load_current(
                request=request,
                stage=EvidencePlanStage.RELEVANCE,
                check_id=check_id,
            )


def _candidate(
    root: Path,
    request: EvidenceLaneProjectionRequest,
    stage: EvidencePlanStage,
) -> dict[str, object]:
    projection = EvidenceLaneProjector(root).project(request)
    return next(
        node["completion_import_candidate"]
        for node in projection["nodes"]
        if node["stage"] == stage.value
    )


def _bound_appraisal_request(root: Path):
    request = _bound_direction_request(
        root,
        attempt_label="completion-import-check-bound-appraisal",
        direction="SUPPORTS",
    )
    appraisal_workflow = PubMedEvidenceAppraisalWorkflow(runs_root=root)
    prepared = appraisal_workflow.prepare(
        task_id=SOURCE_TASK,
        direction_workflow_id=str(request.direction_workflow_id),
        direction_screening_id=str(request.direction_screening_id),
    )
    context = prepared["model_request"]["task_context"]
    prior_root = root / SOURCE_TASK / "workflows" / "appraisal_4d367a1464ee8176"
    proposal = json.loads(
        (prior_root / "evidence_appraisal_proposal.json").read_text(encoding="utf-8")
    )
    proposal.update(
        {"workflow_id": context["workflow_id"], "claim_id": context["claim_id"]}
    )
    appraisal_workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=context["workflow_id"],
        evidence_appraisal_proposal=proposal,
    )
    review = json.loads(
        (prior_root / "evidence_appraisal_scientific_review.json").read_text(
            encoding="utf-8"
        )
    )
    review.update(
        {"workflow_id": context["workflow_id"], "claim_id": context["claim_id"]}
    )
    result = appraisal_workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=context["workflow_id"],
        scientific_review=review,
    )
    manifest = result["evidence_appraisal_manifest"]
    return replace(
        request,
        appraisal_workflow_id=context["workflow_id"],
        appraisal_id=manifest["appraisal_id"],
    )


def _write_canonical(path: Path, payload: dict[str, object]) -> bytes:
    content = (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )
    path.write_bytes(content)
    path.chmod(0o600)
    return content


def _process_prepare_relevance(arguments: tuple[str, str, str]) -> str:
    root, candidate_id, candidate_sha256 = arguments
    result = EvidenceCompletionImportDeterministicChecker(Path(root)).prepare(
        request=_complete_request(),
        stage=EvidencePlanStage.RELEVANCE,
        completion_import_candidate_id=candidate_id,
        candidate_sha256=candidate_sha256,
    )
    return str(result["completion_import_check"]["completion_import_check_id"])
