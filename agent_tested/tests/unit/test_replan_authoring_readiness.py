from __future__ import annotations

import hashlib
import io
import json
import os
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
from pca_research_agent.cli import main as cli_main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.focus_store import FocusedPlanCompilationStore
from pca_research_agent.planning.models import ReplanTrigger
from pca_research_agent.planning.replan_authoring import (
    ReplanAuthoringReadinessError,
    ReplanAuthoringReadinessPacketBuilder,
    ReplanAuthoringReadinessStore,
)
from pca_research_agent.planning.replan_recommendation import (
    OpenAIReplanRecommendationOrchestrator,
)
from pca_research_agent.planning.replanner import (
    ReplanRequest,
    ResearchPlanReplanner,
)
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.providers import OpenAIProviderConfig
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_focused_plan_store import _compilation
from tests.unit.test_openai_replan_recommendation import _ProviderHarness
from tests.unit.test_plan_replanner import _candidate

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _source(root: Path, task_id: str):
    _, _, _, result = _compilation(
        root,
        task_id=task_id,
        decided_at=datetime(2026, 8, 7, 12, 0, tzinfo=UTC),
    )
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    bundle = FocusedPlanCompilationStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    ).persist(result)
    return result.plan, bundle


def _builder(root: Path) -> ReplanAuthoringReadinessPacketBuilder:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return ReplanAuthoringReadinessPacketBuilder(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _readiness_store(root: Path) -> ReplanAuthoringReadinessStore:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return ReplanAuthoringReadinessStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _recommend(
    root: Path,
    *,
    task_id: str,
    plan_id: str,
    action: str = "AUTHOR_NEW_PLAN_CANDIDATE",
) -> dict[str, object]:
    harness = _ProviderHarness(action=action)
    return OpenAIReplanRecommendationOrchestrator(
        runs_root=root,
        client_factory=harness.factory,
    ).run(
        task_id=task_id,
        source_plan_id=plan_id,
        trigger=ReplanTrigger.USER_CHANGE,
        reason="The researcher requested a capability-level plan revision.",
        source_work_node_id=None,
        attempt_label="readiness-test",
        config=OpenAIProviderConfig(model="gpt-test"),
    )


class ReplanAuthoringReadinessTests(unittest.TestCase):
    def test_exact_focused_source_builds_persists_and_current_verifies(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-ready"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(
                root,
                task_id=task_id,
                plan_id=plan.plan_id,
            )
            self.assertEqual(
                recommendation["status"],
                "OPENAI_REPLAN_RECOMMENDATION_COMPLETED",
            )
            call_id = str(recommendation["provider_call"]["call_id"])
            packet = _builder(root).build(
                task_id=task_id,
                recommendation_call_id=call_id,
                source_focused_plan_compilation_id=(
                    compilation.focused_plan_compilation_id
                ),
            )

            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "replan_authoring_readiness_packet.schema.json"
                ).read_text(encoding="utf-8")
            )
            jsonschema.validate(packet, schema)
            self.assertEqual(packet["source_plan_id"], plan.plan_id)
            self.assertEqual(
                packet["supported_change_domain"],
                "CAPABILITY_RESELECTION_ONLY",
            )
            self.assertTrue(packet["runtime_eligible_selections"])
            self.assertEqual(
                {
                    item["node_id"]
                    for item in packet["runtime_eligible_selections"]
                },
                {node.question_node_id for node in plan.nodes},
            )
            self.assertEqual(
                set(packet["authority_constraints"].values()),
                {False},
            )

            store = _readiness_store(root)
            first = store.persist(packet)
            repeated = store.persist(packet)
            current = store.verify_current(first)
            self.assertEqual(first.packet, repeated.packet)
            self.assertEqual(current.packet, packet)
            self.assertEqual(
                first.artifact_index_artifact["artifact_type"],
                "replan_authoring_readiness_artifact_index",
            )

    def test_host_persists_only_readiness_and_denies_authority(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-host"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(root, task_id=task_id, plan_id=plan.plan_id)

            capability_registry, workflow_registry = synthetic_analysis_registries(root)
            result = CodexHostBridge(
                e2n_runs_root=root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            ).prepare_replan_candidate_authoring(
                task_id,
                str(recommendation["provider_call"]["call_id"]),
                compilation.focused_plan_compilation_id,
            )

            self.assertEqual(result["status"], "REPLAN_AUTHORING_READINESS_READY")
            self.assertTrue(result["current_sources_verified"])
            self.assertFalse(result["can_author_plan"])
            self.assertFalse(result["can_create_successor"])
            self.assertFalse(result["can_execute"])
            self.assertEqual(
                result["next_stage"],
                "BOUNDED_REPLAN_CANDIDATE_AUTHORING",
            )
            plan_store = ResearchPlanStore(root)
            self.assertEqual(plan_store.plans(task_id=task_id), (plan,))
            self.assertEqual(
                plan_store.children(task_id=task_id, plan_id=plan.plan_id),
                (),
            )
            self.assertFalse(
                (root / task_id / "replan_authoring" / "candidates").exists()
            )

    def test_host_registry_initialization_failure_keeps_denied_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "pca_research_agent.planning.replan_authoring.CapabilityRegistry",
            side_effect=ValueError("synthetic registry failure"),
        ):
            result = CodexHostBridge(
                e2n_runs_root=Path(temp_dir)
            ).prepare_replan_candidate_authoring(
                "replan-authoring-registry-failure",
                "provider_call_recommendation",
                "focused_compilation_0123456789abcdef",
            )
        self.assertEqual(result["status"], "REPLAN_AUTHORING_READINESS_REJECTED")
        self.assertFalse(result["can_author_plan"])
        self.assertFalse(result["can_create_successor"])
        self.assertFalse(result["can_execute"])

    def test_non_authoring_recommendation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-route"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(
                root,
                task_id=task_id,
                plan_id=plan.plan_id,
                action="REQUEST_RESEARCHER_INPUT",
            )
            with self.assertRaisesRegex(
                ReplanAuthoringReadinessError,
                "did not select AUTHOR_NEW_PLAN_CANDIDATE",
            ):
                _builder(root).build(
                    task_id=task_id,
                    recommendation_call_id=str(
                        recommendation["provider_call"]["call_id"]
                    ),
                    source_focused_plan_compilation_id=(
                        compilation.focused_plan_compilation_id
                    ),
                )

    def test_concurrent_persistence_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-concurrent"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(root, task_id=task_id, plan_id=plan.plan_id)
            packet = _builder(root).build(
                task_id=task_id,
                recommendation_call_id=str(
                    recommendation["provider_call"]["call_id"]
                ),
                source_focused_plan_compilation_id=(
                    compilation.focused_plan_compilation_id
                ),
            )

            def persist(_: int):
                return _readiness_store(root).persist(packet)

            with ThreadPoolExecutor(max_workers=4) as executor:
                bundles = tuple(executor.map(persist, range(4)))
            self.assertEqual(
                {item.replan_authoring_readiness_id for item in bundles},
                {packet["replan_authoring_readiness_id"]},
            )
            self.assertEqual(
                {json.dumps(item.packet, sort_keys=True) for item in bundles},
                {json.dumps(packet, sort_keys=True)},
            )

    def test_store_rejects_self_consistent_packet_without_exact_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-forged"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(root, task_id=task_id, plan_id=plan.plan_id)
            packet = _builder(root).build(
                task_id=task_id,
                recommendation_call_id=str(
                    recommendation["provider_call"]["call_id"]
                ),
                source_focused_plan_compilation_id=(
                    compilation.focused_plan_compilation_id
                ),
            )
            forged = dict(packet)
            forged["recommendation_call_id"] = "provider_call_missing_receipt"
            identity_payload = dict(forged)
            identity_payload.pop("replan_authoring_readiness_id")
            forged["replan_authoring_readiness_id"] = (
                "replan_authoring_"
                + hashlib.sha256(
                    json.dumps(
                        identity_payload,
                        allow_nan=False,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()[:20]
            )
            with self.assertRaises(ReplanAuthoringReadinessError):
                _readiness_store(root).persist(forged)

    def test_verify_current_binds_complete_loaded_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-bundle-binding"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(root, task_id=task_id, plan_id=plan.plan_id)
            packet = _builder(root).build(
                task_id=task_id,
                recommendation_call_id=str(
                    recommendation["provider_call"]["call_id"]
                ),
                source_focused_plan_compilation_id=(
                    compilation.focused_plan_compilation_id
                ),
            )
            store = _readiness_store(root)
            bundle = store.persist(packet)
            changed_index = dict(bundle.artifact_index)
            changed_index["persisted_at_utc"] = "2026-08-07T00:00:00+00:00"
            altered = replace(bundle, artifact_index=changed_index)
            with self.assertRaisesRegex(
                ReplanAuthoringReadinessError,
                "differs from immutable readiness packet",
            ):
                store.verify_current(altered)

    def test_runtime_drift_after_recommendation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-stale"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(
                root,
                task_id=task_id,
                plan_id=plan.plan_id,
            )
            PlanExecutionStore(root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )
            with self.assertRaises(ReplanAuthoringReadinessError):
                _builder(root).build(
                    task_id=task_id,
                    recommendation_call_id=str(
                        recommendation["provider_call"]["call_id"]
                    ),
                    source_focused_plan_compilation_id=(
                        compilation.focused_plan_compilation_id
                    ),
                )

    def test_wrong_focused_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_plan, _ = _source(root, "replan-authoring-first")
            _, second_compilation = _source(root, "replan-authoring-second")
            recommendation = _recommend(
                root,
                task_id=first_plan.task_id,
                plan_id=first_plan.plan_id,
            )
            with self.assertRaises(ReplanAuthoringReadinessError):
                _builder(root).build(
                    task_id=first_plan.task_id,
                    recommendation_call_id=str(
                        recommendation["provider_call"]["call_id"]
                    ),
                    source_focused_plan_compilation_id=(
                        second_compilation.focused_plan_compilation_id
                    ),
                )

    def test_v0_rejects_revision_without_its_own_complete_source_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-revision"
            plan, compilation = _source(root, task_id)
            revision = ResearchPlanReplanner(root).revise(
                request=ReplanRequest(
                    task_id=task_id,
                    source_plan_id=plan.plan_id,
                    trigger=ReplanTrigger.USER_CHANGE,
                    reason="Create a fixture revision with no replan source bundle.",
                    requested_by="fixture-researcher",
                ),
                candidate_plan=_candidate(plan, "authoring-v2"),
            )
            recommendation = _recommend(
                root,
                task_id=task_id,
                plan_id=revision.plan_id,
            )
            with self.assertRaisesRegex(
                ReplanAuthoringReadinessError,
                "exact root focused plan",
            ):
                _builder(root).build(
                    task_id=task_id,
                    recommendation_call_id=str(
                        recommendation["provider_call"]["call_id"]
                    ),
                    source_focused_plan_compilation_id=(
                        compilation.focused_plan_compilation_id
                    ),
                )

    def test_tamper_extra_file_and_hardlink_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-integrity"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(root, task_id=task_id, plan_id=plan.plan_id)
            packet = _builder(root).build(
                task_id=task_id,
                recommendation_call_id=str(
                    recommendation["provider_call"]["call_id"]
                ),
                source_focused_plan_compilation_id=(
                    compilation.focused_plan_compilation_id
                ),
            )
            store = _readiness_store(root)
            bundle = store.persist(packet)
            bundle_root = (
                root
                / task_id
                / "replan_authoring"
                / "readiness"
                / bundle.replan_authoring_readiness_id
            )
            (bundle_root / "unexpected.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ReplanAuthoringReadinessError,
                "unindexed or missing",
            ):
                store.load(
                    task_id=task_id,
                    replan_authoring_readiness_id=(
                        bundle.replan_authoring_readiness_id
                    ),
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-authoring-hardlink"
            plan, compilation = _source(root, task_id)
            recommendation = _recommend(root, task_id=task_id, plan_id=plan.plan_id)
            packet = _builder(root).build(
                task_id=task_id,
                recommendation_call_id=str(
                    recommendation["provider_call"]["call_id"]
                ),
                source_focused_plan_compilation_id=(
                    compilation.focused_plan_compilation_id
                ),
            )
            store = _readiness_store(root)
            bundle = store.persist(packet)
            packet_path = root / bundle.packet_artifact["relative_path"]
            os.link(packet_path, root / "readiness-hardlink.json")
            with self.assertRaisesRegex(
                ReplanAuthoringReadinessError,
                "private regular file",
            ):
                store.load(
                    task_id=task_id,
                    replan_authoring_readiness_id=(
                        bundle.replan_authoring_readiness_id
                    ),
                )

    def test_cli_and_mcp_route_exact_ids(self) -> None:
        expected = {"status": "REPLAN_AUTHORING_READINESS_READY"}
        with patch(
            "pca_research_agent.cli.CodexHostBridge"
        ) as cli_bridge, redirect_stdout(io.StringIO()) as stdout:
            cli_bridge.return_value.prepare_replan_candidate_authoring.return_value = (
                expected
            )
            exit_code = cli_main(
                [
                    "prepare-replan-authoring",
                    "--task-id",
                    "replan-authoring-cli",
                    "--recommendation-call-id",
                    "provider_call_recommendation",
                    "--source-focused-plan-compilation-id",
                    "focused_compilation_0123456789abcdef",
                    "--runs-root",
                    "/tmp/replan-authoring-cli",
                    "--compact",
                ]
            )
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), expected)
        cli_bridge.assert_called_once_with(
            e2n_runs_root=Path("/tmp/replan-authoring-cli")
        )
        cli_bridge.return_value.prepare_replan_candidate_authoring.assert_called_once_with(
            "replan-authoring-cli",
            "provider_call_recommendation",
            "focused_compilation_0123456789abcdef",
        )

        with patch.object(mcp_server, "bridge") as mcp_bridge:
            mcp_bridge.prepare_replan_candidate_authoring.return_value = expected
            result = mcp_server.prepare_replan_candidate_authoring(
                "replan-authoring-mcp",
                "provider_call_recommendation",
                "focused_compilation_0123456789abcdef",
            )
        self.assertEqual(result, expected)
        mcp_bridge.prepare_replan_candidate_authoring.assert_called_once_with(
            "replan-authoring-mcp",
            "provider_call_recommendation",
            "focused_compilation_0123456789abcdef",
        )


if __name__ == "__main__":
    unittest.main()
