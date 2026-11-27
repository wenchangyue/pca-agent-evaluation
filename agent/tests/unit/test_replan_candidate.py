from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import jsonschema

from pca_research_agent import mcp_server
from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistration,
    AnalysisWorkflowRegistry,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.cli import main as cli_main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.focus import (
    FocusCapabilitySelection,
    FocusedPlanCompiler,
    FocusedPlanReviewer,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.planning.replan_authoring import (
    ReplanAuthoringReadinessPacketBuilder,
    ReplanAuthoringReadinessStore,
    _artifact_reference,
    _canonical_json,
)
from pca_research_agent.planning.replan_candidate import (
    ReplanCandidateCompiler,
    ReplanCandidateError,
    ReplanCandidateStore,
    ReplanCapabilitySelection,
    ReplanSelectionDecision,
    _candidate_from_payload,
    _candidate_id,
    _candidate_index,
    _validate_selection_decisions,
)
from pca_research_agent.planning.replan_review import ReplanReviewPacketBuilder
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_focused_plan_compiler import (
    _ApprovingReviewClient,
    _persist_source,
    _source,
    _survival_node,
)
from tests.unit.test_replan_authoring_readiness import (
    _recommend,
)
from tests.unit.test_replan_authoring_readiness import (
    _source as _default_ready_source,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PRIMARY_CAPABILITY = "pca.survival.tp53_pfs"
_PRIMARY_VERSION = "0.1.0"
_ALTERNATIVE_VERSION = "0.2.0"


class _AlternativeWorkflowRegistry:
    def __init__(self, capability_registry: CapabilityRegistry) -> None:
        self._base = AnalysisWorkflowRegistry(capability_registry)
        primary = self._base.by_capability(
            _PRIMARY_CAPABILITY,
            _PRIMARY_VERSION,
        )
        self._alternative = replace(
            primary,
            cli_name="tp53-pfs-survival-v2-fixture",
            workflow_version=_ALTERNATIVE_VERSION,
            capability_version=_ALTERNATIVE_VERSION,
        )

    def by_capability(
        self,
        capability_id: str,
        capability_version: str,
    ) -> AnalysisWorkflowRegistration:
        if (capability_id, capability_version) == (
            _PRIMARY_CAPABILITY,
            _ALTERNATIVE_VERSION,
        ):
            return self._alternative
        return self._base.by_capability(capability_id, capability_version)


def _alternative_registries(
    root: Path,
) -> tuple[CapabilityRegistry, _AlternativeWorkflowRegistry]:
    fixture_root = root / "fixture_registry"
    capabilities_root = fixture_root / "capabilities"
    policies_root = fixture_root / "capability_policies"
    shutil.copytree(PROJECT_ROOT / "registry" / "capabilities", capabilities_root)
    policies_root.mkdir(parents=True)
    policy_path = policies_root / "selection.json"
    shutil.copy2(
        PROJECT_ROOT / "registry" / "capability_policies" / "selection.json",
        policy_path,
    )

    descriptor_path = capabilities_root / "tp53_pfs_survival.json"
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    descriptor["resource_ids"] = ["pca.test_fixture.synthetic_local_data"]
    descriptor_path.write_text(
        json.dumps(descriptor, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    alternative = dict(descriptor)
    alternative["version"] = _ALTERNATIVE_VERSION
    alternative["name"] = "TP53 PFS alternative workflow fixture"
    alternative["description"] = (
        "Test-only exact alternative for bounded replan candidate validation."
    )
    (capabilities_root / "tp53_pfs_survival_v2_fixture.json").write_text(
        json.dumps(alternative, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    primary_policy = next(
        item
        for item in policy["policies"]
        if item["capability_id"] == _PRIMARY_CAPABILITY
        and item["version"] == _PRIMARY_VERSION
    )
    alternative_policy = dict(primary_policy)
    alternative_policy["version"] = _ALTERNATIVE_VERSION
    policy["policies"].append(alternative_policy)
    policy_path.write_text(
        json.dumps(policy, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    capability_registry = CapabilityRegistry(
        registry_path=capabilities_root,
        playbook_registry_path=(PROJECT_ROOT / "registry" / "research_playbooks"),
        selection_policy_registry_path=policy_path,
    )
    return (
        capability_registry,
        _AlternativeWorkflowRegistry(capability_registry),
    )


def _candidate_source(root: Path, *, task_id: str):
    registry, workflows = _alternative_registries(root)
    graph, source_review = _source(
        "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
    )
    source = _persist_source(
        root,
        task_id=task_id,
        graph=graph,
        review=source_review,
    )
    compiler = FocusedPlanCompiler(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
        now=lambda: datetime(2026, 8, 7, 16, 0, tzinfo=UTC),
    )
    candidate = compiler.propose(
        task_id=task_id,
        decomposition_bundle_id=source.decomposition_bundle_id,
        source_graph=graph,
        source_review=source_review,
        selections=(
            FocusCapabilitySelection(
                node_id=_survival_node(graph).node_id,
                capability_id=_PRIMARY_CAPABILITY,
                version=_PRIMARY_VERSION,
                focus_reason="Persist the exact primary fixture before replanning.",
            ),
        ),
        proposed_by="planner-fixture",
        proposal_reason="Create the root focused source for bounded replanning.",
    )
    review = FocusedPlanReviewer(
        _ApprovingReviewClient(
            summary="The exact root focused source is approved."
        )
    ).review(candidate)
    result = compiler.finalize(
        candidate=candidate,
        review_receipt=review,
        researcher_id="researcher-fixture",
        decision_reason="Approve only the primary exact source Capability.",
        reviewed_all_node_exclusions=True,
        reviewed_all_capability_class_gaps=True,
        reviewed_all_dependency_omissions=True,
        confirms_full_scope_claim_false=True,
        confirms_omitted_scope_remains_uncompleted=True,
        approved_experimental_capabilities=(
            f"{_PRIMARY_CAPABILITY}@{_PRIMARY_VERSION}",
        ),
    )
    compilation = FocusedPlanCompilationStore(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
    ).persist(result)
    recommendation = _recommend(
        root,
        task_id=task_id,
        plan_id=result.plan.plan_id,
    )
    packet = ReplanAuthoringReadinessPacketBuilder(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
    ).build(
        task_id=task_id,
        recommendation_call_id=str(recommendation["provider_call"]["call_id"]),
        source_focused_plan_compilation_id=(
            compilation.focused_plan_compilation_id
        ),
    )
    readiness = ReplanAuthoringReadinessStore(
        root,
        capability_registry=registry,
        workflow_registry=workflows,
    ).persist(packet)
    return registry, workflows, result.plan, readiness


def _alternative_selection(source_plan) -> tuple[ReplanCapabilitySelection, ...]:
    node = source_plan.nodes[0]
    return (
        ReplanCapabilitySelection(
            node_id=node.question_node_id,
            capability_class=node.capability_class,
            capability_id=_PRIMARY_CAPABILITY,
            version=_ALTERNATIVE_VERSION,
            selection_reason=(
                "Use the exact alternative after the verified replan trigger."
            ),
        ),
    )


class ReplanCandidateTests(unittest.TestCase):
    def test_cross_node_retained_approval_cannot_approve_changed_selection(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id="replan-candidate-cross-node-approval",
            )
            del registry, workflows, readiness
            base = source_plan.nodes[0]
            unchanged_source = replace(
                base,
                work_node_id="source-unchanged",
                question_node_id="question-unchanged",
                capability_version=_ALTERNATIVE_VERSION,
            )
            changed_source = replace(
                base,
                work_node_id="source-changed",
                question_node_id="question-changed",
            )
            unchanged_candidate = replace(
                unchanged_source,
                work_node_id="candidate-unchanged",
            )
            changed_candidate = replace(
                changed_source,
                work_node_id="candidate-changed",
                capability_version=_ALTERNATIVE_VERSION,
                approval_status="APPROVED",
            )
            decisions = (
                ReplanSelectionDecision(
                    node_id="question-unchanged",
                    capability_class=base.capability_class,
                    source_capability_id=_PRIMARY_CAPABILITY,
                    source_version=_ALTERNATIVE_VERSION,
                    selected_capability_id=_PRIMARY_CAPABILITY,
                    selected_version=_ALTERNATIVE_VERSION,
                    selected_maturity="EXPERIMENTAL",
                    selected_requires_approval=True,
                    selection_reason="Retain only this node's exact approval.",
                    changed=False,
                ),
                ReplanSelectionDecision(
                    node_id="question-changed",
                    capability_class=base.capability_class,
                    source_capability_id=_PRIMARY_CAPABILITY,
                    source_version=_PRIMARY_VERSION,
                    selected_capability_id=_PRIMARY_CAPABILITY,
                    selected_version=_ALTERNATIVE_VERSION,
                    selected_maturity="EXPERIMENTAL",
                    selected_requires_approval=True,
                    selection_reason="This changed node requires a new approval.",
                    changed=True,
                ),
            )
            source_by_key = {
                (item.question_node_id, item.capability_class): item
                for item in (unchanged_source, changed_source)
            }
            candidate_by_key = {
                (item.question_node_id, item.capability_class): item
                for item in (unchanged_candidate, changed_candidate)
            }

            with self.assertRaisesRegex(
                ReplanCandidateError,
                "Changed experimental Capability was auto-approved",
            ):
                _validate_selection_decisions(
                    source_by_key=source_by_key,
                    candidate_by_key=candidate_by_key,
                    decisions=decisions,
                )

    def test_host_rejects_noop_and_preserves_denied_authority(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-host-noop"
            plan, compilation = _default_ready_source(root, task_id)
            recommendation = _recommend(
                root,
                task_id=task_id,
                plan_id=plan.plan_id,
            )
            capability_registry, workflow_registry = synthetic_analysis_registries(
                root
            )
            packet = ReplanAuthoringReadinessPacketBuilder(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            ).build(
                task_id=task_id,
                recommendation_call_id=str(
                    recommendation["provider_call"]["call_id"]
                ),
                source_focused_plan_compilation_id=(
                    compilation.focused_plan_compilation_id
                ),
            )
            readiness = ReplanAuthoringReadinessStore(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            ).persist(packet)
            node = plan.nodes[0]

            result = CodexHostBridge(
                e2n_runs_root=root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            ).propose_replan_candidate(
                task_id,
                readiness.replan_authoring_readiness_id,
                [
                    {
                        "node_id": node.question_node_id,
                        "capability_class": node.capability_class,
                        "capability_id": node.capability_id,
                        "version": node.capability_version,
                        "selection_reason": "Keep the current version.",
                    }
                ],
                "codex-host-fixture",
                "This no-op must fail before persistence.",
            )

            self.assertEqual(result["status"], "REPLAN_CANDIDATE_REJECTED")
            self.assertFalse(result["can_create_successor"])
            self.assertFalse(result["can_execute"])
            self.assertEqual(
                ResearchPlanStore(root).plans(task_id=task_id),
                (plan,),
            )
            self.assertFalse(
                (root / task_id / "replan_authoring" / "candidates").exists()
            )

    def test_exact_alternative_compiles_persists_without_successor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-positive"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            compiler = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            candidate = compiler.compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="codex-host-fixture",
                proposal_reason=(
                    "Replace only the exact Capability version and preserve scope."
                ),
            )

            schema = json.loads(
                (PROJECT_ROOT / "schemas" / "replan_candidate.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            jsonschema.validate(candidate.to_dict(), schema)
            self.assertEqual(candidate.status, "INDEPENDENT_REPLAN_REVIEW_REQUIRED")
            self.assertEqual(
                candidate.next_stage,
                "REPLAN_INDEPENDENT_REVIEW",
            )
            self.assertEqual(
                candidate.fresh_candidate_plan.nodes[0].capability_version,
                _ALTERNATIVE_VERSION,
            )
            self.assertFalse(candidate.fresh_candidate_plan.can_execute)
            self.assertEqual(
                candidate.requested_experimental_approvals,
                (f"{_PRIMARY_CAPABILITY}@{_ALTERNATIVE_VERSION}",),
            )
            self.assertEqual(set(candidate.authority_constraints.values()), {False})

            store = ReplanCandidateStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            first = store.persist(candidate)
            repeated = store.persist(candidate)
            current = store.verify_current(first)
            self.assertEqual(first.artifact_index, repeated.artifact_index)
            self.assertEqual(current.candidate, candidate)

            plans = ResearchPlanStore(root).plans(task_id=task_id)
            self.assertEqual(plans, (source_plan,))
            self.assertEqual(
                ResearchPlanStore(root).children(
                    task_id=task_id,
                    plan_id=source_plan.plan_id,
                ),
                (),
            )

    def test_legacy_v1_candidate_remains_loadable_and_current(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-legacy-v1"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            current = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="legacy-candidate-author",
                proposal_reason="Preserve the immutable v1.0 candidate contract.",
            )
            legacy = replace(
                current,
                schema_version="1.0.0",
                replan_candidate_id="",
                next_stage="REPLAN_INDEPENDENT_REVIEW_NOT_IMPLEMENTED",
            )
            legacy = replace(
                legacy,
                replan_candidate_id=_candidate_id(legacy.to_dict()),
            )
            store = ReplanCandidateStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            persisted = store.persist(legacy)

            self.assertEqual(persisted.candidate, legacy)
            self.assertEqual(store.verify_current(persisted), persisted)
            packet = ReplanReviewPacketBuilder(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).build(
                task_id=task_id,
                replan_candidate_id=legacy.replan_candidate_id,
            )
            self.assertEqual(packet["schema_version"], "1.1.0")
            self.assertEqual(packet["candidate_schema_version"], "1.0.0")
            self.assertEqual(
                packet["candidate_next_stage"],
                "REPLAN_INDEPENDENT_REVIEW_NOT_IMPLEMENTED",
            )
            self.assertTrue(packet["legacy_candidate_admitted_for_review"])
            self.assertEqual(
                ResearchPlanStore(root).plans(task_id=task_id),
                (source_plan,),
            )

    def test_same_or_unlisted_selection_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-invalid"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            compiler = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            source_node = source_plan.nodes[0]
            with self.assertRaisesRegex(
                ReplanCandidateError,
                "change at least one exact version",
            ):
                compiler.compile(
                    task_id=task_id,
                    replan_authoring_readiness_id=(
                        readiness.replan_authoring_readiness_id
                    ),
                    selections=(
                        ReplanCapabilitySelection(
                            node_id=source_node.question_node_id,
                            capability_class=source_node.capability_class,
                            capability_id=source_node.capability_id,
                            version=source_node.capability_version,
                            selection_reason="Keep the current exact version.",
                        ),
                    ),
                    authored_by="codex-host-fixture",
                    proposal_reason="Invalid no-op proposal.",
                )
            with self.assertRaisesRegex(
                ReplanCandidateError,
                "outside the exact readiness allow-list",
            ):
                compiler.compile(
                    task_id=task_id,
                    replan_authoring_readiness_id=(
                        readiness.replan_authoring_readiness_id
                    ),
                    selections=(
                        ReplanCapabilitySelection(
                            node_id=source_node.question_node_id,
                            capability_class=source_node.capability_class,
                            capability_id="pca.unregistered.fake",
                            version="9.9.9",
                            selection_reason="Attempt an unlisted Capability.",
                        ),
                    ),
                    authored_by="codex-host-fixture",
                    proposal_reason="Invalid allow-list bypass.",
                )

    def test_stale_event_head_blocks_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-stale"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            candidate = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="codex-host-fixture",
                proposal_reason="Compile before the event head changes.",
            )
            PlanExecutionStore(root).start_attempt(
                plan=source_plan,
                work_node_id=source_plan.nodes[0].work_node_id,
            )
            with self.assertRaises(ReplanCandidateError):
                ReplanCandidateStore(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).persist(candidate)
            self.assertFalse(
                (
                    root
                    / task_id
                    / "replan_authoring"
                    / "candidates"
                    / candidate.replan_candidate_id
                ).exists()
            )

    def test_failed_prepublication_validation_leaves_no_candidate_target(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-prepublication"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            candidate = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="codex-host-fixture",
                proposal_reason="Fail closed before publishing the target.",
            )
            store = ReplanCandidateStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            with patch.object(
                store,
                "_verify_historical",
                side_effect=ReplanCandidateError(
                    "Synthetic prepublication provenance failure"
                ),
            ), self.assertRaisesRegex(
                ReplanCandidateError,
                "prepublication provenance failure",
            ):
                store.persist(candidate)

            self.assertFalse(
                (
                    root
                    / task_id
                    / "replan_authoring"
                    / "candidates"
                    / candidate.replan_candidate_id
                ).exists()
            )

    def test_focused_source_error_is_wrapped_and_host_denies_authority(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = ReplanCandidateStore(root)
            with patch.object(
                store,
                "_load",
                side_effect=FocusedPlanCompilationStoreError(
                    "Synthetic focused source failure"
                ),
            ), self.assertRaisesRegex(
                ReplanCandidateError,
                "storage integrity check failed",
            ):
                store.load(
                    task_id="replan-candidate-error-fixture",
                    replan_candidate_id="replan_candidate_0123456789abcdef0123",
                )

            with patch(
                "pca_research_agent.host_bridge.ReplanCandidateCompiler.compile",
                side_effect=FocusedPlanCompilationStoreError(
                    "Synthetic focused source failure"
                ),
            ):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).propose_replan_candidate(
                    "replan-candidate-error-fixture",
                    "replan_authoring_0123456789abcdef0123",
                    [],
                    "codex-host-fixture",
                    "Return a denied envelope for known focused-source errors.",
                )
        self.assertEqual(result["status"], "REPLAN_CANDIDATE_REJECTED")
        self.assertEqual(
            {result[key] for key in result if key.startswith("can_")},
            {False},
        )

    def test_historical_load_survives_stale_head_but_current_verify_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-historical"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            candidate = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="codex-host-fixture",
                proposal_reason="Preserve a frozen candidate after source staleness.",
            )
            store = ReplanCandidateStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            persisted = store.persist(candidate)

            PlanExecutionStore(root).start_attempt(
                plan=source_plan,
                work_node_id=source_plan.nodes[0].work_node_id,
            )

            historical = store.load(
                task_id=task_id,
                replan_candidate_id=candidate.replan_candidate_id,
            )
            self.assertEqual(historical, persisted)
            with self.assertRaises(ReplanCandidateError):
                store.verify_current(historical)

    def test_concurrent_persistence_and_integrity_checks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-concurrent"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            candidate = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="codex-host-fixture",
                proposal_reason="Concurrent immutable candidate fixture.",
            )

            def persist(_: int):
                return ReplanCandidateStore(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).persist(candidate)

            with ThreadPoolExecutor(max_workers=4) as executor:
                bundles = tuple(executor.map(persist, range(4)))
            self.assertEqual(
                {item.replan_candidate_id for item in bundles},
                {candidate.replan_candidate_id},
            )
            bundle_root = (
                root
                / task_id
                / "replan_authoring"
                / "candidates"
                / candidate.replan_candidate_id
            )
            (bundle_root / "unexpected.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ReplanCandidateError,
                "unindexed or missing",
            ):
                ReplanCandidateStore(
                    root,
                    capability_registry=registry,
                    workflow_registry=workflows,
                ).load(
                    task_id=task_id,
                    replan_candidate_id=candidate.replan_candidate_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-hardlink"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            candidate = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="codex-host-fixture",
                proposal_reason="Hard-link integrity fixture.",
            )
            store = ReplanCandidateStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            bundle = store.persist(candidate)
            candidate_path = root / bundle.candidate_artifact["relative_path"]
            os.link(candidate_path, root / "candidate-hardlink.json")
            with self.assertRaisesRegex(
                ReplanCandidateError,
                "private regular file",
            ):
                store.load(
                    task_id=task_id,
                    replan_candidate_id=candidate.replan_candidate_id,
                )

    def test_resigned_auto_approval_forgery_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-candidate-resigned-forgery"
            registry, workflows, source_plan, readiness = _candidate_source(
                root,
                task_id=task_id,
            )
            store = ReplanCandidateStore(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            )
            candidate = ReplanCandidateCompiler(
                root,
                capability_registry=registry,
                workflow_registry=workflows,
            ).compile(
                task_id=task_id,
                replan_authoring_readiness_id=(
                    readiness.replan_authoring_readiness_id
                ),
                selections=_alternative_selection(source_plan),
                authored_by="codex-host-fixture",
                proposal_reason="Create a target for a re-signed forgery fixture.",
            )
            original = store.persist(candidate)
            payload = candidate.to_dict()
            forged_plan = payload["fresh_candidate_plan"]
            forged_plan["nodes"][0]["approval_status"] = "APPROVED"
            forged_plan["nodes"][0]["status"] = "READY"
            forged_plan["status"] = "READY"
            forged_plan["next_stage"] = "EXECUTION"
            forged_plan["warnings"] = []
            forged_plan["can_execute"] = True
            payload["requested_experimental_approvals"] = []
            plan_content = _canonical_json(forged_plan) + b"\n"
            payload["fresh_candidate_plan_sha256"] = hashlib.sha256(
                plan_content
            ).hexdigest()
            payload["replan_candidate_id"] = _candidate_id(payload)
            forged = _candidate_from_payload(payload)

            candidates_root = (
                root / task_id / "replan_authoring" / "candidates"
            )
            target = candidates_root / forged.replan_candidate_id
            target.mkdir(mode=0o700)
            candidate_content = _canonical_json(payload) + b"\n"
            candidate_artifact = _artifact_reference(
                "replan_candidate",
                (target / "replan_candidate.json")
                .relative_to(root)
                .as_posix(),
                candidate_content,
            )
            index = _candidate_index(
                candidate=forged,
                persisted_at_utc=str(
                    original.artifact_index["persisted_at_utc"]
                ),
                candidate_artifact=candidate_artifact,
            )
            candidate_path = target / "replan_candidate.json"
            index_path = target / "artifact_index.json"
            candidate_path.write_bytes(candidate_content)
            index_path.write_bytes(_canonical_json(index) + b"\n")
            candidate_path.chmod(0o600)
            index_path.chmod(0o600)

            with self.assertRaisesRegex(
                ReplanCandidateError,
                "Changed experimental Capability was auto-approved",
            ):
                store.load(
                    task_id=task_id,
                    replan_candidate_id=forged.replan_candidate_id,
                )

    def test_cli_and_mcp_route_exact_bounded_contract(self) -> None:
        expected = {"status": "REPLAN_CANDIDATE_PERSISTED"}
        selections = [
            {
                "node_id": "node-1",
                "capability_class": "survival_analysis",
                "capability_id": _PRIMARY_CAPABILITY,
                "version": _ALTERNATIVE_VERSION,
                "selection_reason": "Use the exact alternative.",
            }
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            selection_path = Path(temp_dir) / "selections.json"
            selection_path.write_text(
                json.dumps(selections),
                encoding="utf-8",
            )
            with patch(
                "pca_research_agent.cli.CodexHostBridge"
            ) as cli_bridge, redirect_stdout(io.StringIO()) as stdout:
                cli_bridge.return_value.propose_replan_candidate.return_value = expected
                exit_code = cli_main(
                    [
                        "propose-replan-candidate",
                        "--task-id",
                        "replan-candidate-cli",
                        "--replan-authoring-readiness-id",
                        "replan_authoring_0123456789abcdef0123",
                        "--selections-file",
                        str(selection_path),
                        "--authored-by",
                        "codex-host",
                        "--proposal-reason",
                        "Compile one bounded replacement.",
                        "--runs-root",
                        "/tmp/replan-candidate-cli",
                        "--compact",
                    ]
                )
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), expected)
        cli_bridge.return_value.propose_replan_candidate.assert_called_once_with(
            "replan-candidate-cli",
            "replan_authoring_0123456789abcdef0123",
            selections,
            "codex-host",
            "Compile one bounded replacement.",
        )

        with patch.object(mcp_server, "bridge") as mcp_bridge:
            mcp_bridge.propose_replan_candidate.return_value = expected
            result = mcp_server.propose_replan_candidate(
                "replan-candidate-mcp",
                "replan_authoring_0123456789abcdef0123",
                selections,
                "codex-host",
                "Compile one bounded replacement.",
            )
        self.assertEqual(result, expected)
        mcp_bridge.propose_replan_candidate.assert_called_once_with(
            "replan-candidate-mcp",
            "replan_authoring_0123456789abcdef0123",
            selections,
            "codex-host",
            "Compile one bounded replacement.",
        )


if __name__ == "__main__":
    unittest.main()
