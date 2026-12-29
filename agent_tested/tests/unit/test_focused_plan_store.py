from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.planning import focus_store as focus_store_module
from pca_research_agent.planning.focus import (
    FocusCapabilitySelection,
    FocusedPlanCompiler,
    FocusedPlanReviewer,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
    FocusedPlanEntryStore,
)
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.review.service import ScientificReviewer
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _ApprovingReviewClient:
    def __init__(self, summary: str) -> None:
        self._summary = summary

    def review_question_graph(self, payload):
        graph = payload["research_question_graph"]
        return {
            "overall_recommendation": "APPROVE",
            "dimension_results": [
                {
                    "dimension": dimension,
                    "verdict": "PASS",
                    "rationale": f"{dimension} passes for this scope.",
                    "affected_node_ids": [],
                }
                for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
            ],
            "node_reviews": [
                {
                    "node_id": node["node_id"],
                    "verdict": "KEEP",
                    "rationale": "The node is proportionate to the scope.",
                    "revised_question": None,
                }
                for node in graph["nodes"]
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": [],
            "revision_instructions": [],
            "summary": self._summary,
        }


def _compilation(root: Path, *, task_id: str, decided_at: datetime):
    request = DispatchRequest(
        raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。"
    )
    graph = ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )
    source_review = ScientificReviewer(
        _ApprovingReviewClient("The full source graph is approved.")
    ).review(graph)
    bundle = TaskDecompositionBundleStore(root).persist(
        task_id=task_id,
        intent=graph.intent,
        question_graph=graph,
        scientific_review=source_review,
        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
    )
    survival_node = next(
        node
        for node in graph.nodes
        if node.node_id == "single_gene_or_protein__clinical_association"
    )
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    compiler = FocusedPlanCompiler(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        now=lambda: decided_at,
    )
    candidate = compiler.propose(
        task_id=task_id,
        decomposition_bundle_id=bundle.decomposition_bundle_id,
        source_graph=graph,
        source_review=source_review,
        selections=(
            FocusCapabilitySelection(
                node_id=survival_node.node_id,
                capability_id="pca.survival.tp53_pfs",
                version="0.1.0",
                focus_reason="Persist one exact registered validation slice.",
            ),
        ),
        proposed_by="planner-agent",
        proposal_reason="Focused Store integrity fixture.",
    )
    receipt = FocusedPlanReviewer(
        _ApprovingReviewClient("The limited focused graph is approved.")
    ).review(candidate)
    result = compiler.finalize(
        candidate=candidate,
        review_receipt=receipt,
        researcher_id="researcher-yue",
        decision_reason="Approve only this limited execution slice.",
        reviewed_all_node_exclusions=True,
        reviewed_all_capability_class_gaps=True,
        reviewed_all_dependency_omissions=True,
        confirms_full_scope_claim_false=True,
        confirms_omitted_scope_remains_uncompleted=True,
        approved_experimental_capabilities=(
            "pca.survival.tp53_pfs@0.1.0",
        ),
    )
    return compiler, candidate, receipt, result


def _entry_store(root: Path, **kwargs) -> FocusedPlanEntryStore:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return FocusedPlanEntryStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        **kwargs,
    )


def _compilation_store(root: Path, **kwargs) -> FocusedPlanCompilationStore:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return FocusedPlanCompilationStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        **kwargs,
    )


class FocusedPlanEntryStoreTests(unittest.TestCase):
    def test_candidate_and_approved_review_are_immutable_id_handoffs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, receipt, _ = _compilation(
                root,
                task_id="focused-entry-positive",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _entry_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            first_candidate = store.persist_candidate(candidate)
            repeated_candidate = store.persist_candidate(candidate)
            first_review = store.persist_review(
                candidate=candidate,
                review_receipt=receipt,
            )
            repeated_review = store.persist_review(
                candidate=candidate,
                review_receipt=receipt,
            )

            self.assertEqual(first_candidate.candidate, candidate)
            self.assertEqual(
                first_candidate.artifact_index,
                repeated_candidate.artifact_index,
            )
            self.assertEqual(first_review.review_receipt, receipt)
            self.assertEqual(
                first_review.artifact_index,
                repeated_review.artifact_index,
            )
            self.assertEqual(
                first_review.source_candidate_artifact,
                first_candidate.candidate_artifact,
            )
            candidate_root = (
                root
                / candidate.task_id
                / "focused_plan_candidates"
                / candidate.focused_plan_candidate_id
            )
            self.assertEqual(
                {path.name for path in candidate_root.iterdir()},
                {"candidate", "reviews"},
            )
            self.assertEqual(
                {path.name for path in (candidate_root / "candidate").iterdir()},
                {"focused_plan_candidate.json", "artifact_index.json"},
            )
            review_root = (
                candidate_root
                / "reviews"
                / receipt.focused_plan_review_receipt_id
            )
            self.assertEqual(
                {path.name for path in review_root.iterdir()},
                {"focused_plan_review_receipt.json", "artifact_index.json"},
            )
            self.assertEqual(candidate_root.stat().st_mode & 0o077, 0)
            self.assertEqual(review_root.stat().st_mode & 0o077, 0)

    def test_concurrent_candidate_and_review_persistence_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, receipt, _ = _compilation(
                root,
                task_id="focused-entry-concurrent",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )

            def persist_candidate(_):
                return _entry_store(
                    root,
                    now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
                ).persist_candidate(candidate)

            with ThreadPoolExecutor(max_workers=4) as executor:
                candidates = tuple(executor.map(persist_candidate, range(4)))
            self.assertEqual(
                {item.focused_plan_candidate_id for item in candidates},
                {candidate.focused_plan_candidate_id},
            )

            def persist_review(_):
                return _entry_store(
                    root,
                    now=lambda: datetime(2026, 8, 5, 12, 2, tzinfo=UTC),
                ).persist_review(candidate=candidate, review_receipt=receipt)

            with ThreadPoolExecutor(max_workers=4) as executor:
                reviews = tuple(executor.map(persist_review, range(4)))
            self.assertEqual(
                {item.focused_plan_review_receipt_id for item in reviews},
                {receipt.focused_plan_review_receipt_id},
            )

    def test_candidate_tamper_and_unindexed_file_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, _, _ = _compilation(
                root,
                task_id="focused-entry-tamper",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _entry_store(root)
            store.persist_candidate(candidate)
            candidate_bundle_root = (
                root
                / candidate.task_id
                / "focused_plan_candidates"
                / candidate.focused_plan_candidate_id
                / "candidate"
            )
            candidate_path = candidate_bundle_root / "focused_plan_candidate.json"
            payload = json.loads(candidate_path.read_text(encoding="utf-8"))
            payload["proposal_reason"] = "Tampered after persistence."
            candidate_path.write_text(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(FocusedPlanCompilationStoreError):
                store.load_candidate(
                    task_id=candidate.task_id,
                    focused_plan_candidate_id=candidate.focused_plan_candidate_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, _, _ = _compilation(
                root,
                task_id="focused-entry-extra",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _entry_store(root)
            store.persist_candidate(candidate)
            candidate_root = (
                root
                / candidate.task_id
                / "focused_plan_candidates"
                / candidate.focused_plan_candidate_id
                / "candidate"
            )
            (candidate_root / "unexpected.json").write_text("{}\n")
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "unindexed or missing files",
            ):
                store.load_candidate(
                    task_id=candidate.task_id,
                    focused_plan_candidate_id=candidate.focused_plan_candidate_id,
                )

    def test_candidate_symlink_and_review_hardlink_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, receipt, _ = _compilation(
                root,
                task_id="focused-entry-links",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _entry_store(root)
            store.persist_candidate(candidate)
            candidate_path = (
                root
                / candidate.task_id
                / "focused_plan_candidates"
                / candidate.focused_plan_candidate_id
                / "candidate"
                / "focused_plan_candidate.json"
            )
            external = root / "focused-candidate-copy.json"
            external.write_bytes(candidate_path.read_bytes())
            candidate_path.unlink()
            candidate_path.symlink_to(external)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "must not contain symlinks",
            ):
                store.load_candidate(
                    task_id=candidate.task_id,
                    focused_plan_candidate_id=candidate.focused_plan_candidate_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, receipt, _ = _compilation(
                root,
                task_id="focused-entry-hardlink",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _entry_store(root)
            store.persist_candidate(candidate)
            review = store.persist_review(
                candidate=candidate,
                review_receipt=receipt,
            )
            review_path = root / review.review_receipt_artifact["relative_path"]
            os.link(review_path, root / "focused-review-hard-link.json")
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "regular, unlinked file",
            ):
                store.load_review(
                    task_id=candidate.task_id,
                    focused_plan_candidate_id=candidate.focused_plan_candidate_id,
                    focused_plan_review_receipt_id=(
                        receipt.focused_plan_review_receipt_id
                    ),
                )

    def test_review_receipt_for_another_candidate_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, first_candidate, first_receipt, _ = _compilation(
                root,
                task_id="focused-entry-first",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            _, second_candidate, _, _ = _compilation(
                root,
                task_id="focused-entry-second",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _entry_store(root)
            store.persist_candidate(first_candidate)
            store.persist_candidate(second_candidate)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "belongs to another candidate",
            ):
                store.persist_review(
                    candidate=second_candidate,
                    review_receipt=first_receipt,
                )

    def test_pending_candidate_fails_closed_after_registry_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, _, _ = _compilation(
                root,
                task_id="focused-entry-registry-drift",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            _entry_store(root).persist_candidate(candidate)

            config_root = root / "future-entry-registry"
            capability_root = config_root / "capabilities"
            policy_root = config_root / "capability_policies"
            playbook_root = config_root / "research_playbooks"
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "capabilities",
                capability_root,
            )
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "capability_policies",
                policy_root,
            )
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "research_playbooks",
                playbook_root,
            )
            classes_path = capability_root / "classes.json"
            classes = json.loads(classes_path.read_text(encoding="utf-8"))
            classes["registry_version"] = "v0.25.1"
            classes_path.write_text(
                json.dumps(classes, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            policy_path = policy_root / "selection.json"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            policy["registry_version"] = "v0.25.1"
            policy_path.write_text(
                json.dumps(policy, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            future_registry = CapabilityRegistry(
                capability_root,
                playbook_registry_path=playbook_root,
                selection_policy_registry_path=policy_path,
            )
            future_store = FocusedPlanEntryStore(
                root,
                capability_registry=future_registry,
                workflow_registry=AnalysisWorkflowRegistry(future_registry),
            )
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "Registry changed after focus proposal",
            ):
                future_store.load_candidate(
                    task_id=candidate.task_id,
                    focused_plan_candidate_id=candidate.focused_plan_candidate_id,
                )


class FocusedPlanCompilationStoreTests(unittest.TestCase):
    def test_persist_load_idempotency_and_lost_response_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            decided_at = datetime(2026, 8, 5, 12, 0, tzinfo=UTC)
            compiler, candidate, _, result = _compilation(
                root,
                task_id="focused-store-positive",
                decided_at=decided_at,
            )
            compiler.verify_result(result)
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            first = store.persist(result)
            repeated = store.persist(result)
            loaded = store.load(
                task_id=result.manifest.task_id,
                focused_plan_compilation_id=(
                    result.manifest.focused_plan_compilation_id
                ),
            )
            recovered = store.find_by_candidate(
                task_id=result.manifest.task_id,
                focused_plan_candidate_id=candidate.focused_plan_candidate_id,
            )

            self.assertEqual(first.result, result)
            self.assertEqual(repeated.artifact_index, first.artifact_index)
            self.assertEqual(loaded.result, result)
            self.assertIsNotNone(recovered)
            self.assertEqual(
                recovered.focused_plan_compilation_id,
                result.manifest.focused_plan_compilation_id,
            )
            self.assertEqual(len(first.artifact_index["files"]), 6)
            self.assertEqual(
                first.artifact_index["source_decomposition_bundle_artifact"],
                candidate.source_decomposition_bundle_artifact,
            )
            self.assertEqual(
                first.persisted_plan_artifact,
                first.artifact_index["persisted_plan_artifact"],
            )
            self.assertEqual(
                first.registry_snapshot["registry_version"],
                candidate.registry_version,
            )
            self.assertEqual(
                len(first.registry_snapshot["analysis_workflow_registrations"]),
                1,
            )
            bundle_root = (
                root
                / result.manifest.task_id
                / "focused_plans"
                / result.manifest.focused_plan_compilation_id
            )
            self.assertEqual(
                {path.name for path in bundle_root.iterdir()},
                {
                    "focused_plan_candidate.json",
                    "focused_plan_review_receipt.json",
                    "focused_plan_researcher_decision.json",
                    "research_plan_graph.json",
                    "focused_plan_compilation_manifest.json",
                    "focused_plan_registry_snapshot.json",
                    "artifact_index.json",
                },
            )
            self.assertEqual(bundle_root.stat().st_mode & 0o077, 0)
            self.assertTrue(
                all(path.stat().st_mode & 0o077 == 0 for path in bundle_root.iterdir())
            )
            self.assertEqual(store.verify_current(first).result, result)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "differs from immutable focused bundle",
            ):
                store.verify_current(replace(first, artifact_index={}))

    def test_same_candidate_cannot_gain_a_second_compilation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_compiler, candidate, receipt, first_result = _compilation(
                root,
                task_id="focused-store-one-decision",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            del first_compiler
            capability_registry, workflow_registry = synthetic_analysis_registries(
                root
            )
            second_result = FocusedPlanCompiler(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
                now=lambda: datetime(2026, 8, 5, 12, 2, tzinfo=UTC),
            ).finalize(
                candidate=candidate,
                review_receipt=receipt,
                researcher_id="researcher-yue",
                decision_reason="Approve only this limited execution slice.",
                reviewed_all_node_exclusions=True,
                reviewed_all_capability_class_gaps=True,
                reviewed_all_dependency_omissions=True,
                confirms_full_scope_claim_false=True,
                confirms_omitted_scope_remains_uncompleted=True,
                approved_experimental_capabilities=(
                    "pca.survival.tp53_pfs@0.1.0",
                ),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 3, tzinfo=UTC),
            )
            store.persist(first_result)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "already has a different immutable compilation",
            ):
                store.persist(second_result)

    def test_concurrent_exact_persistence_returns_one_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-concurrent",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )

            def persist_once(_):
                return _compilation_store(
                    root,
                    now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
                ).persist(result)

            with ThreadPoolExecutor(max_workers=4) as executor:
                bundles = tuple(executor.map(persist_once, range(4)))
            self.assertEqual(
                {bundle.focused_plan_compilation_id for bundle in bundles},
                {result.manifest.focused_plan_compilation_id},
            )
            inventory = root / result.manifest.task_id / "focused_plans"
            self.assertEqual(
                [
                    path.name
                    for path in inventory.iterdir()
                    if path.is_dir() and not path.name.startswith(".")
                ],
                [result.manifest.focused_plan_compilation_id],
            )

    def test_modified_payload_fails_deterministic_replay(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-tamper",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            store.persist(result)
            candidate_path = (
                root
                / result.manifest.task_id
                / "focused_plans"
                / result.manifest.focused_plan_compilation_id
                / "focused_plan_candidate.json"
            )
            payload = json.loads(candidate_path.read_text(encoding="utf-8"))
            payload["proposal_reason"] = "Tampered after persistence."
            candidate_path.write_text(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(FocusedPlanCompilationStoreError):
                store.load(
                    task_id=result.manifest.task_id,
                    focused_plan_compilation_id=(
                        result.manifest.focused_plan_compilation_id
                    ),
                )

    def test_unindexed_file_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-extra-file",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            bundle = store.persist(result)
            bundle_root = (
                root
                / bundle.task_id
                / "focused_plans"
                / bundle.focused_plan_compilation_id
            )
            (bundle_root / "unexpected.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "unindexed or missing files",
            ):
                store.load(
                    task_id=bundle.task_id,
                    focused_plan_compilation_id=bundle.focused_plan_compilation_id,
                )

    def test_symlink_and_hard_link_artifacts_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-links",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            bundle = store.persist(result)
            bundle_root = (
                root
                / bundle.task_id
                / "focused_plans"
                / bundle.focused_plan_compilation_id
            )
            candidate_path = bundle_root / "focused_plan_candidate.json"
            external = root / "candidate-copy.json"
            external.write_bytes(candidate_path.read_bytes())
            candidate_path.unlink()
            candidate_path.symlink_to(external)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "must not contain symlinks",
            ):
                store.load(
                    task_id=bundle.task_id,
                    focused_plan_compilation_id=bundle.focused_plan_compilation_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-directory-link",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            bundle = store.persist(result)
            bundle_root = (
                root
                / bundle.task_id
                / "focused_plans"
                / bundle.focused_plan_compilation_id
            )
            relocated = root / bundle.task_id / "relocated-focused-bundle"
            bundle_root.rename(relocated)
            bundle_root.symlink_to(relocated, target_is_directory=True)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "path must not contain symlinks",
            ):
                store.load(
                    task_id=bundle.task_id,
                    focused_plan_compilation_id=bundle.focused_plan_compilation_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-hard-link",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            bundle = store.persist(result)
            manifest_path = (
                root
                / bundle.task_id
                / "focused_plans"
                / bundle.focused_plan_compilation_id
                / "focused_plan_compilation_manifest.json"
            )
            os.link(manifest_path, root / "manifest-hard-link.json")
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "regular, unlinked file",
            ):
                store.load(
                    task_id=bundle.task_id,
                    focused_plan_compilation_id=bundle.focused_plan_compilation_id,
                )

    def test_recovery_without_inventory_is_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = _compilation_store(root)
            self.assertIsNone(
                store.find_by_candidate(
                    task_id="focused-store-absent",
                    focused_plan_candidate_id="focused_candidate_0000000000000000",
                )
            )
            self.assertFalse((root / "focused-store-absent").exists())
            empty_focus_root = root / "focused-store-empty" / "focused_plans"
            empty_focus_root.mkdir(parents=True, mode=0o700)
            self.assertIsNone(
                store.find_by_candidate(
                    task_id="focused-store-empty",
                    focused_plan_candidate_id="focused_candidate_0000000000000000",
                )
            )

    def test_snapshot_anchors_playbooks_and_exact_workflow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-snapshot-anchor",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            bundle = store.persist(result)

            changed_playbook = deepcopy(bundle.registry_snapshot)
            source = changed_playbook["research_playbook_files"][0]
            source["content"]["title"] += " changed"
            source["sha256"] = focus_store_module._sha256(
                focus_store_module._canonical_json_bytes(source["content"])
            )
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "snapshot digest failed integrity check",
            ):
                store._verify_against_snapshot(
                    changed_playbook,
                    result=result,
                )

            changed_workflow = deepcopy(bundle.registry_snapshot)
            changed_workflow["analysis_workflow_registrations"][0][
                "workflow_id"
            ] = "pca.forged.workflow"
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "snapshot cannot be reconstructed",
            ):
                store._verify_against_snapshot(
                    changed_workflow,
                    result=result,
                )

    def test_hardlinked_registry_sources_can_be_snapshotted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-hardlinked-registry",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            config_root = root / "hardlinked-registry"
            capability_root = config_root / "capabilities"
            policy_root = config_root / "capability_policies"
            playbook_root = config_root / "research_playbooks"
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "capabilities",
                capability_root,
                copy_function=os.link,
            )
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "capability_policies",
                policy_root,
                copy_function=os.link,
            )
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "research_playbooks",
                playbook_root,
                copy_function=os.link,
            )
            self.assertGreater((capability_root / "classes.json").stat().st_nlink, 1)
            registry = CapabilityRegistry(
                capability_root,
                playbook_registry_path=playbook_root,
                selection_policy_registry_path=policy_root / "selection.json",
            )
            bundle = FocusedPlanCompilationStore(
                root,
                capability_registry=registry,
                workflow_registry=AnalysisWorkflowRegistry(registry),
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            ).persist(result)
            self.assertEqual(bundle.result, result)

    def test_first_focused_plans_directory_creation_is_fsynced(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-parent-fsync",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            calls: list[Path] = []
            original = focus_store_module._fsync_directory

            def record(path: Path) -> None:
                calls.append(path)
                original(path)

            with patch.object(
                focus_store_module,
                "_fsync_directory",
                side_effect=record,
            ):
                _compilation_store(
                    root,
                    now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
                ).persist(result)
            task_root = (root / result.manifest.task_id).resolve()
            plan_bundle = task_root / "plans" / result.plan.plan_id
            for expected in (task_root, task_root / "plans", plan_bundle):
                self.assertIn(expected, calls)

    def test_recovery_rejects_unsafe_staging_and_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, candidate, _, result = _compilation(
                root,
                task_id="focused-store-recovery-safety",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            store.persist(result)
            focus_root = root / result.manifest.task_id / "focused_plans"
            staging_link = focus_root / ".focus_staging_forged"
            staging_link.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "unsafe staging entry",
            ):
                store.find_by_candidate(
                    task_id=result.manifest.task_id,
                    focused_plan_candidate_id=(
                        candidate.focused_plan_candidate_id
                    ),
                )
            staging_link.unlink()
            lock_path = focus_root / ".focused_plans.lock"
            lock_path.chmod(0o644)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "private regular file",
            ):
                store.find_by_candidate(
                    task_id=result.manifest.task_id,
                    focused_plan_candidate_id=(
                        candidate.focused_plan_candidate_id
                    ),
                )

    def test_historical_load_survives_registry_upgrade_but_current_check_fails(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, _, _, result = _compilation(
                root,
                task_id="focused-store-registry-upgrade",
                decided_at=datetime(2026, 8, 5, 12, 0, tzinfo=UTC),
            )
            original_store = _compilation_store(
                root,
                now=lambda: datetime(2026, 8, 5, 12, 1, tzinfo=UTC),
            )
            original_store.persist(result)

            config_root = root / "future-registry"
            capability_root = config_root / "capabilities"
            policy_root = config_root / "capability_policies"
            playbook_root = config_root / "research_playbooks"
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "capabilities",
                capability_root,
            )
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "capability_policies",
                policy_root,
            )
            shutil.copytree(
                root / ".synthetic_analysis_registry" / "research_playbooks",
                playbook_root,
            )
            classes_path = capability_root / "classes.json"
            classes = json.loads(classes_path.read_text(encoding="utf-8"))
            classes["registry_version"] = "v0.25.1"
            classes_path.write_text(
                json.dumps(classes, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            policy_path = policy_root / "selection.json"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            policy["registry_version"] = "v0.25.1"
            policy_path.write_text(
                json.dumps(policy, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            future_registry = CapabilityRegistry(
                capability_root,
                playbook_registry_path=playbook_root,
                selection_policy_registry_path=policy_path,
            )
            future_store = FocusedPlanCompilationStore(
                root,
                capability_registry=future_registry,
                workflow_registry=AnalysisWorkflowRegistry(future_registry),
            )
            historical = future_store.load(
                task_id=result.manifest.task_id,
                focused_plan_compilation_id=(
                    result.manifest.focused_plan_compilation_id
                ),
            )
            self.assertEqual(historical.result, result)
            with self.assertRaisesRegex(
                FocusedPlanCompilationStoreError,
                "Playbook Registry changed",
            ):
                future_store.verify_current(historical)


if __name__ == "__main__":
    unittest.main()
