from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pca_research_agent import mcp_server
from pca_research_agent.cli import main
from pca_research_agent.host_bridge import (
    CodexHostBridge,
    FocusedPlanHostBridgeError,
)
from pca_research_agent.planning.focus import FocusedPlanError
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanEntryStore,
)
from pca_research_agent.providers import (
    OpenAIFocusedPlanReviewClient,
    OpenAIFocusedPlanSelectionClient,
)
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_focused_plan_compiler import (
    _ApprovingReviewClient,
    _persist_source,
    _source,
    _survival_node,
)
from tests.unit.test_openai_focused_plan_selection_provider import (
    SCHEMA_ROOT,
    _FakeOpenAIClient,
    _FakeResponse,
)
from tests.unit.test_openai_focused_plan_selection_provider import (
    _selection as _provider_selection,
)


def _selection(graph) -> list[dict[str, str]]:
    return [
        {
            "node_id": _survival_node(graph).node_id,
            "capability_id": "pca.survival.tp53_pfs",
            "version": "0.1.0",
            "focus_reason": "Run one exact registered validation slice.",
        }
    ]


def _decision() -> dict[str, object]:
    return {
        "action": "APPROVE_FOCUSED_EXECUTION",
        "researcher_id": "researcher-yue",
        "decision_reason": "Approve only the explicitly limited execution slice.",
        "reviewed_all_node_exclusions": True,
        "reviewed_all_capability_class_gaps": True,
        "reviewed_all_dependency_omissions": True,
        "confirms_full_scope_claim_false": True,
        "confirms_omitted_scope_remains_uncompleted": True,
        "approved_experimental_capabilities": [
            "pca.survival.tp53_pfs@0.1.0"
        ],
    }


def _synthetic_bridge(root: Path) -> CodexHostBridge:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return CodexHostBridge(
        e2n_runs_root=root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _synthetic_entry_store(root: Path) -> FocusedPlanEntryStore:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return FocusedPlanEntryStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


def _synthetic_compilation_store(root: Path) -> FocusedPlanCompilationStore:
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    return FocusedPlanCompilationStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )


class FocusedPlanHostBridgeTests(unittest.TestCase):
    def test_host_runs_openai_focused_review_and_persists_v1_1(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-openai-review"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            bridge = _synthetic_bridge(root)
            proposed = bridge.propose_focused_plan(
                task_id,
                source.decomposition_bundle_id,
                _selection(graph),
                "planner-agent",
                "Create one honest executable validation slice.",
            )
            candidate = _synthetic_entry_store(root).load_candidate(
                task_id=task_id,
                focused_plan_candidate_id=proposed["focused_plan_candidate_id"],
            ).candidate
            provider_output = _ApprovingReviewClient(
                summary="The bounded focus and visible omissions are approved."
            ).review_question_graph(proposed["model_request"])
            fake_sdk = _FakeOpenAIClient(_FakeResponse(provider_output))

            def provider_factory(**kwargs):
                return OpenAIFocusedPlanReviewClient(
                    **kwargs,
                    client=fake_sdk,
                    schema_root=SCHEMA_ROOT,
                    call_id_factory=lambda: "provider_call_host_focused_review",
                )

            with patch(
                "pca_research_agent.host_bridge.OpenAIFocusedPlanReviewClient",
                side_effect=provider_factory,
            ):
                reviewed = bridge.run_openai_focused_plan_review(
                    task_id,
                    candidate.focused_plan_candidate_id,
                )

            self.assertEqual(
                reviewed["status"],
                "OPENAI_FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED",
            )
            self.assertEqual(
                reviewed["provider_call"]["call_id"],
                "provider_call_host_focused_review",
            )
            stored = _synthetic_entry_store(root).load_review(
                task_id=task_id,
                focused_plan_candidate_id=candidate.focused_plan_candidate_id,
                focused_plan_review_receipt_id=reviewed[
                    "focused_plan_review_receipt_id"
                ],
            )
            self.assertEqual(stored.review_receipt.schema_version, "1.1.0")
            self.assertEqual(
                stored.review_receipt.review_provider_call_id,
                "provider_call_host_focused_review",
            )
            self.assertIsNotNone(reviewed["researcher_decision_contract"])

    def test_host_does_not_call_provider_without_runtime_candidate(self) -> None:
        graph, source_review = _source(
            "系统研究 BRCA2 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-openai-not-ready"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            with patch(
                "pca_research_agent.host_bridge.OpenAIFocusedPlanSelectionClient",
                autospec=True,
            ) as provider_client:
                result = _synthetic_bridge(root).run_openai_focused_plan_proposal(
                    task_id,
                    source.decomposition_bundle_id,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_PROPOSAL_NOT_READY",
            )
            provider_client.assert_not_called()
            self.assertFalse((root / task_id / "provider_calls").exists())

    def test_host_maps_runtime_registry_mismatch_before_provider_call(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-runtime-registry-mismatch"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            with (
                patch(
                    "pca_research_agent.host_bridge."
                    "focused_plan_runtime_eligible_selections",
                    side_effect=FocusedPlanError("runtime registry mismatch"),
                ),
                patch(
                    "pca_research_agent.host_bridge."
                    "OpenAIFocusedPlanSelectionClient",
                    autospec=True,
                ) as provider_client,
            ):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).run_openai_focused_plan_proposal(
                    task_id,
                    source.decomposition_bundle_id,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_PROPOSAL_ARTIFACT_REJECTED",
            )
            provider_client.assert_not_called()
            self.assertFalse((root / task_id / "provider_calls").exists())

    def test_host_does_not_call_provider_when_intent_blocks_public_data(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系；数据审计项目发布正式 "
            "release 前不要下载或分析数据。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-pre-audit-not-ready"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            with patch(
                "pca_research_agent.host_bridge.OpenAIFocusedPlanSelectionClient",
                autospec=True,
            ) as provider_client:
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).run_openai_focused_plan_proposal(
                    task_id,
                    source.decomposition_bundle_id,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_PROPOSAL_NOT_READY",
            )
            self.assertEqual(result["disposition"], "REVIEW_REQUIRED")
            self.assertEqual(
                result["dataset_audit_verification_status"],
                "NOT_IMPLEMENTED",
            )
            self.assertEqual(len(result["execution_constraints"]), 2)
            provider_client.assert_not_called()
            self.assertFalse((root / task_id / "provider_calls").exists())
            self.assertFalse((root / task_id / "focused_plan_candidates").exists())

    def test_host_runs_bounded_openai_selection_and_persists_v1_1(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-openai"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            fake_sdk = _FakeOpenAIClient(
                _FakeResponse(_provider_selection(_survival_node(graph).node_id))
            )

            def provider_factory(**kwargs):
                return OpenAIFocusedPlanSelectionClient(
                    **kwargs,
                    client=fake_sdk,
                    schema_root=SCHEMA_ROOT,
                    call_id_factory=lambda: "provider_call_host_focused",
                )

            with patch(
                "pca_research_agent.host_bridge.OpenAIFocusedPlanSelectionClient",
                side_effect=provider_factory,
            ):
                result = _synthetic_bridge(root).run_openai_focused_plan_proposal(
                    task_id,
                    source.decomposition_bundle_id,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_PROPOSAL_COMPLETED",
            )
            self.assertEqual(
                result["provider_call"]["call_id"],
                "provider_call_host_focused",
            )
            self.assertIn("focus_provenance", result["model_request"])
            stored = _synthetic_entry_store(root).load_candidate(
                task_id=task_id,
                focused_plan_candidate_id=result["focused_plan_candidate_id"],
            )
            self.assertEqual(stored.candidate.schema_version, "1.1.0")
            self.assertEqual(
                stored.candidate.proposal_provider_call_id,
                "provider_call_host_focused",
            )
            self.assertEqual(len(fake_sdk.responses.calls), 1)

    def test_host_rejects_openai_selection_absent_from_runtime(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-openai-rejected"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            rejected_output = _provider_selection(_survival_node(graph).node_id)
            rejected_output["selections"][0]["capability_id"] = (  # type: ignore[index]
                "pca.evidence.pubmed_search"
            )
            fake_sdk = _FakeOpenAIClient(_FakeResponse(rejected_output))

            def provider_factory(**kwargs):
                return OpenAIFocusedPlanSelectionClient(
                    **kwargs,
                    client=fake_sdk,
                    schema_root=SCHEMA_ROOT,
                    call_id_factory=lambda: "provider_call_host_rejected",
                )

            with patch(
                "pca_research_agent.host_bridge.OpenAIFocusedPlanSelectionClient",
                side_effect=provider_factory,
            ):
                result = _synthetic_bridge(root).run_openai_focused_plan_proposal(
                    task_id,
                    source.decomposition_bundle_id,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_PROPOSAL_CANDIDATE_REJECTED",
            )
            self.assertEqual(
                result["provider_call"]["call_id"],
                "provider_call_host_rejected",
            )
            self.assertFalse(
                (root / task_id / "focused_plan_candidates").exists()
            )

    def test_host_runs_review_decision_persistence_and_recovery(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-positive"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            bridge = _synthetic_bridge(root)

            proposed = bridge.propose_focused_plan(
                task_id,
                source.decomposition_bundle_id,
                _selection(graph),
                "planner-agent",
                "Create one honest executable validation slice.",
            )
            self.assertEqual(
                proposed["status"],
                "FOCUSED_PLAN_SCIENTIFIC_REVIEW_REQUIRED",
            )
            self.assertIn("focus_provenance", proposed["model_request"])
            self.assertNotIn("candidate", proposed)
            self.assertLess(
                len(json.dumps(proposed, ensure_ascii=False).encode("utf-8")),
                32_000,
            )
            stored_candidate = _synthetic_entry_store(root).load_candidate(
                task_id=task_id,
                focused_plan_candidate_id=proposed["focused_plan_candidate_id"],
            )
            self.assertEqual(
                stored_candidate.candidate_artifact,
                proposed["candidate_artifact"],
            )
            reproposed = bridge.propose_focused_plan(
                task_id,
                source.decomposition_bundle_id,
                _selection(graph),
                "planner-agent",
                "Create one honest executable validation slice.",
            )
            self.assertEqual(reproposed, proposed)
            review_payload = _ApprovingReviewClient(
                summary="The limited focused graph is approved."
            ).review_question_graph(proposed["model_request"])

            reviewed = bridge.finalize_focused_plan_review(
                task_id,
                proposed["focused_plan_candidate_id"],
                review_payload,
            )
            self.assertEqual(
                reviewed["status"],
                "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED",
            )
            self.assertEqual(
                reviewed["researcher_decision_contract"][
                    "required_experimental_capabilities"
                ],
                ["pca.survival.tp53_pfs@0.1.0"],
            )
            self.assertNotIn("review_receipt", reviewed)
            stored_review = _synthetic_entry_store(root).load_review(
                task_id=task_id,
                focused_plan_candidate_id=proposed["focused_plan_candidate_id"],
                focused_plan_review_receipt_id=(
                    reviewed["focused_plan_review_receipt_id"]
                ),
            )
            self.assertEqual(
                stored_review.review_receipt_artifact,
                reviewed["review_receipt_artifact"],
            )
            rereviewed = bridge.finalize_focused_plan_review(
                task_id,
                proposed["focused_plan_candidate_id"],
                review_payload,
            )
            self.assertEqual(rereviewed, reviewed)

            persisted = bridge.confirm_focused_plan_decision(
                task_id,
                proposed["focused_plan_candidate_id"],
                reviewed["focused_plan_review_receipt_id"],
                _decision(),
            )
            self.assertEqual(
                persisted["status"],
                "FOCUSED_PLAN_COMPILATION_PERSISTED",
            )
            self.assertTrue(persisted["current_registry_verified"])
            self.assertTrue(persisted["can_execute"])
            self.assertFalse(persisted["full_scope_claim"])
            self.assertEqual(
                sum(
                    item["coverage_state"] == "COVERED_BY_FOCUS"
                    for item in persisted["e2n_scope_seed"]
                ),
                1,
            )
            self.assertEqual(
                sum(
                    item["coverage_state"] == "UNCOVERED"
                    for item in persisted["e2n_scope_seed"]
                ),
                len(graph.nodes) - 1,
            )

            recovered = bridge.get_focused_plan_compilation(
                task_id,
                proposed["focused_plan_candidate_id"],
            )
            self.assertEqual(
                recovered["status"],
                "FOCUSED_PLAN_COMPILATION_RECOVERED",
            )
            self.assertEqual(
                recovered["focused_plan_compilation_id"],
                persisted["focused_plan_compilation_id"],
            )
            stored = _synthetic_compilation_store(root).load(
                task_id=task_id,
                focused_plan_compilation_id=persisted[
                    "focused_plan_compilation_id"
                ],
            )
            self.assertEqual(stored.result.plan.plan_id, persisted["plan_id"])

    def test_host_rejects_unknown_candidate_and_false_attestation(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-host-tamper"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            bridge = _synthetic_bridge(root)
            proposed = bridge.propose_focused_plan(
                task_id,
                source.decomposition_bundle_id,
                _selection(graph),
                "planner-agent",
                "Create one honest executable validation slice.",
            )
            review_payload = _ApprovingReviewClient(
                summary="The limited focused graph is approved."
            ).review_question_graph(proposed["model_request"])

            revise_payload = json.loads(json.dumps(review_payload))
            revise_payload["overall_recommendation"] = "REVISE"
            revise_payload["node_reviews"][0]["verdict"] = "REVISE"
            revise_payload["node_reviews"][0]["revised_question"] = (
                "Revise the focused scientific question before execution."
            )
            revise_payload["revision_instructions"] = [
                "Narrow the endpoint definition before execution."
            ]
            revise_result = bridge.finalize_focused_plan_review(
                task_id,
                proposed["focused_plan_candidate_id"],
                revise_payload,
            )
            self.assertEqual(
                revise_result["status"],
                "FOCUSED_PLAN_REVISION_REQUIRED",
            )
            self.assertIsNone(revise_result["researcher_decision_contract"])
            self.assertIsNone(revise_result["review_receipt_artifact"])
            self.assertIsNone(revise_result["review_index_artifact"])

            with self.assertRaisesRegex(
                FocusedPlanHostBridgeError,
                "absent or unsafe",
            ):
                bridge.finalize_focused_plan_review(
                    task_id,
                    "focused_candidate_0000000000000000",
                    review_payload,
                )

            reviewed = bridge.finalize_focused_plan_review(
                task_id,
                proposed["focused_plan_candidate_id"],
                review_payload,
            )
            bad_decision = _decision()
            bad_decision["reviewed_all_node_exclusions"] = "true"
            with self.assertRaisesRegex(
                FocusedPlanHostBridgeError,
                "attestation must be boolean",
            ):
                bridge.confirm_focused_plan_decision(
                    task_id,
                    proposed["focused_plan_candidate_id"],
                    reviewed["focused_plan_review_receipt_id"],
                    bad_decision,
                )

    def test_recovery_reports_absence_without_creating_a_compilation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = CodexHostBridge(
                e2n_runs_root=Path(directory)
            ).get_focused_plan_compilation(
                "focused-host-empty",
                "focused_candidate_1111111111111111",
            )
        self.assertEqual(result["status"], "FOCUSED_PLAN_COMPILATION_NOT_FOUND")


class FocusedPlanCliTests(unittest.TestCase):
    @staticmethod
    def _write_json(root: Path, name: str, value: object) -> Path:
        path = root / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_focused_cli_commands_route_exact_inputs(self) -> None:
        selections = [{"node_id": "node-a"}]
        review = {"overall_recommendation": "APPROVE"}
        decision = _decision()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selections_path = self._write_json(root, "selections.json", selections)
            review_path = self._write_json(root, "review.json", review)
            decision_path = self._write_json(root, "decision.json", decision)
            with patch(
                "pca_research_agent.cli.CodexHostBridge",
                autospec=True,
            ) as bridge:
                bridge.return_value.propose_focused_plan.return_value = {
                    "status": "FOCUSED_PLAN_SCIENTIFIC_REVIEW_REQUIRED"
                }
                bridge.return_value.finalize_focused_plan_review.return_value = {
                    "status": "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
                }
                bridge.return_value.confirm_focused_plan_decision.return_value = {
                    "status": "FOCUSED_PLAN_COMPILATION_PERSISTED"
                }
                bridge.return_value.get_focused_plan_compilation.return_value = {
                    "status": "FOCUSED_PLAN_COMPILATION_RECOVERED"
                }
                commands = (
                    [
                        "propose-focused-plan",
                        "--task-id",
                        "task-a",
                        "--decomposition-bundle-id",
                        "decomposition_1111111111111111",
                        "--selections-file",
                        str(selections_path),
                        "--proposed-by",
                        "planner-agent",
                        "--proposal-reason",
                        "One limited slice.",
                    ],
                    [
                        "review-focused-plan",
                        "--task-id",
                        "task-a",
                        "--focused-plan-candidate-id",
                        "focused_candidate_1111111111111111",
                        "--review-file",
                        str(review_path),
                    ],
                    [
                        "decide-focused-plan",
                        "--task-id",
                        "task-a",
                        "--focused-plan-candidate-id",
                        "focused_candidate_1111111111111111",
                        "--focused-plan-review-receipt-id",
                        "focused_review_2222222222222222",
                        "--decision-file",
                        str(decision_path),
                    ],
                    [
                        "get-focused-plan-compilation",
                        "--task-id",
                        "task-a",
                        "--focused-plan-candidate-id",
                        "focused_candidate_1111111111111111",
                    ],
                )
                for command in commands:
                    with redirect_stdout(StringIO()):
                        self.assertEqual(
                            main([*command, "--runs-root", directory, "--compact"]),
                            0,
                        )

        bridge.return_value.propose_focused_plan.assert_called_once_with(
            "task-a",
            "decomposition_1111111111111111",
            selections,
            "planner-agent",
            "One limited slice.",
        )
        bridge.return_value.finalize_focused_plan_review.assert_called_once_with(
            "task-a",
            "focused_candidate_1111111111111111",
            review,
        )
        bridge.return_value.confirm_focused_plan_decision.assert_called_once_with(
            "task-a",
            "focused_candidate_1111111111111111",
            "focused_review_2222222222222222",
            decision,
        )
        bridge.return_value.get_focused_plan_compilation.assert_called_once_with(
            "task-a",
            "focused_candidate_1111111111111111",
        )

    def test_openai_focused_cli_and_mcp_route_exact_inputs(self) -> None:
        completed = {"status": "OPENAI_FOCUSED_PLAN_PROPOSAL_COMPLETED"}
        with tempfile.TemporaryDirectory() as directory:
            output = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    autospec=True,
                ) as cli_bridge,
                redirect_stdout(output),
            ):
                cli_bridge.return_value.run_openai_focused_plan_proposal.return_value = (
                    completed
                )
                self.assertEqual(
                    main(
                        [
                            "propose-openai-focused-plan",
                            "--task-id",
                            "task-openai",
                            "--decomposition-bundle-id",
                            "decomposition_1111111111111111",
                            "--openai-model",
                            "gpt-5.6-sol",
                            "--openai-reasoning-effort",
                            "high",
                            "--openai-timeout-seconds",
                            "90",
                            "--openai-max-retries",
                            "1",
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
                cli_bridge.return_value.run_openai_focused_plan_proposal.assert_called_once_with(
                    "task-openai",
                    "decomposition_1111111111111111",
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                    timeout_seconds=90.0,
                    max_retries=1,
                )
            self.assertEqual(json.loads(output.getvalue()), completed)

            orchestrated = {
                "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED"
            }
            output = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    autospec=True,
                ) as cli_bridge,
                redirect_stdout(output),
            ):
                cli_bridge.return_value.run_openai_focused_plan_orchestration.return_value = (
                    orchestrated
                )
                self.assertEqual(
                    main(
                        [
                            "run-openai-focused-plan",
                            "--task-id",
                            "task-openai",
                            "--decomposition-bundle-id",
                            "decomposition_1111111111111111",
                            "--attempt-label",
                            "attempt-2",
                            "--openai-reasoning-effort",
                            "high",
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
                cli_bridge.return_value.run_openai_focused_plan_orchestration.assert_called_once_with(
                    "task-openai",
                    "decomposition_1111111111111111",
                    attempt_label="attempt-2",
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                    timeout_seconds=120.0,
                    max_retries=2,
                )
            self.assertEqual(json.loads(output.getvalue()), orchestrated)

            reviewed = {
                "status": "OPENAI_FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
            }
            output = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    autospec=True,
                ) as cli_bridge,
                redirect_stdout(output),
            ):
                cli_bridge.return_value.run_openai_focused_plan_review.return_value = (
                    reviewed
                )
                self.assertEqual(
                    main(
                        [
                            "review-openai-focused-plan",
                            "--task-id",
                            "task-openai",
                            "--focused-plan-candidate-id",
                            "focused_candidate_1111111111111111",
                            "--openai-reasoning-effort",
                            "high",
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
                cli_bridge.return_value.run_openai_focused_plan_review.assert_called_once_with(
                    "task-openai",
                    "focused_candidate_1111111111111111",
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                    timeout_seconds=120.0,
                    max_retries=2,
                )
            self.assertEqual(json.loads(output.getvalue()), reviewed)

        with patch.object(mcp_server, "bridge", autospec=True) as mcp_bridge:
            mcp_bridge.run_openai_focused_plan_proposal.return_value = completed
            self.assertEqual(
                mcp_server.run_openai_focused_plan_proposal(
                    "task-openai",
                    "decomposition_1111111111111111",
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                ),
                completed,
            )
            mcp_bridge.run_openai_focused_plan_proposal.assert_called_once_with(
                "task-openai",
                "decomposition_1111111111111111",
                model="gpt-5.6-sol",
                reasoning_effort="high",
            )
            mcp_bridge.run_openai_focused_plan_review.return_value = reviewed
            self.assertEqual(
                mcp_server.run_openai_focused_plan_review(
                    "task-openai",
                    "focused_candidate_1111111111111111",
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                ),
                reviewed,
            )
            mcp_bridge.run_openai_focused_plan_review.assert_called_once_with(
                "task-openai",
                "focused_candidate_1111111111111111",
                model="gpt-5.6-sol",
                reasoning_effort="high",
            )
            mcp_bridge.run_openai_focused_plan_orchestration.return_value = (
                orchestrated
            )
            self.assertEqual(
                mcp_server.run_openai_focused_plan_orchestration(
                    "task-openai",
                    "decomposition_1111111111111111",
                    attempt_label="attempt-2",
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                ),
                orchestrated,
            )
            mcp_bridge.run_openai_focused_plan_orchestration.assert_called_once_with(
                "task-openai",
                "decomposition_1111111111111111",
                attempt_label="attempt-2",
                model="gpt-5.6-sol",
                reasoning_effort="high",
            )

    def test_real_focused_cli_chain_persists_and_recovers(self) -> None:
        graph, source_review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_id = "focused-cli-positive"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=source_review,
            )
            selections_path = self._write_json(
                root,
                "real_selections.json",
                _selection(graph),
            )

            def bridge_factory(*args, **kwargs):
                del args
                return _synthetic_bridge(Path(kwargs["e2n_runs_root"]))

            output = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    side_effect=bridge_factory,
                ),
                redirect_stdout(output),
            ):
                self.assertEqual(
                    main(
                        [
                            "propose-focused-plan",
                            "--task-id",
                            task_id,
                            "--decomposition-bundle-id",
                            source.decomposition_bundle_id,
                            "--selections-file",
                            str(selections_path),
                            "--proposed-by",
                            "planner-agent",
                            "--proposal-reason",
                            "Create one honest executable validation slice.",
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
            proposed = json.loads(output.getvalue())
            review_payload = _ApprovingReviewClient(
                summary="The limited focused graph is approved."
            ).review_question_graph(proposed["model_request"])
            review_path = self._write_json(
                root,
                "real_review.json",
                review_payload,
            )

            output = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    side_effect=bridge_factory,
                ),
                redirect_stdout(output),
            ):
                self.assertEqual(
                    main(
                        [
                            "review-focused-plan",
                            "--task-id",
                            task_id,
                            "--focused-plan-candidate-id",
                            proposed["focused_plan_candidate_id"],
                            "--review-file",
                            str(review_path),
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
            reviewed = json.loads(output.getvalue())
            decision_path = self._write_json(
                root,
                "real_decision.json",
                _decision(),
            )

            output = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    side_effect=bridge_factory,
                ),
                redirect_stdout(output),
            ):
                self.assertEqual(
                    main(
                        [
                            "decide-focused-plan",
                            "--task-id",
                            task_id,
                            "--focused-plan-candidate-id",
                            proposed["focused_plan_candidate_id"],
                            "--focused-plan-review-receipt-id",
                            reviewed["focused_plan_review_receipt_id"],
                            "--decision-file",
                            str(decision_path),
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
            persisted = json.loads(output.getvalue())
            self.assertEqual(
                persisted["status"],
                "FOCUSED_PLAN_COMPILATION_PERSISTED",
            )

            output = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    side_effect=bridge_factory,
                ),
                redirect_stdout(output),
            ):
                self.assertEqual(
                    main(
                        [
                            "get-focused-plan-compilation",
                            "--task-id",
                            task_id,
                            "--focused-plan-candidate-id",
                            proposed["focused_plan_candidate_id"],
                            "--runs-root",
                            directory,
                            "--compact",
                        ]
                    ),
                    0,
                )
            recovered = json.loads(output.getvalue())
            self.assertEqual(
                recovered["focused_plan_compilation_id"],
                persisted["focused_plan_compilation_id"],
            )

    def test_focused_cli_separates_input_domain_and_programming_errors(self) -> None:
        stderr = StringIO()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            malformed = root / "malformed.json"
            malformed.write_text("{", encoding="utf-8")
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "propose-focused-plan",
                        "--task-id",
                        "task-a",
                        "--decomposition-bundle-id",
                        "decomposition_1111111111111111",
                        "--selections-file",
                        str(malformed),
                        "--proposed-by",
                        "planner-agent",
                        "--proposal-reason",
                        "One slice.",
                    ]
                )
            self.assertEqual(raised.exception.code, 2)
            self.assertNotIn("Traceback", stderr.getvalue())

            valid = self._write_json(root, "selections.json", [])
            stderr = StringIO()
            with (
                patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
                redirect_stderr(stderr),
            ):
                bridge.return_value.propose_focused_plan.side_effect = (
                    FocusedPlanHostBridgeError("focused source bundle is missing")
                )
                self.assertEqual(
                    main(
                        [
                            "propose-focused-plan",
                            "--task-id",
                            "task-a",
                            "--decomposition-bundle-id",
                            "decomposition_1111111111111111",
                            "--selections-file",
                            str(valid),
                            "--proposed-by",
                            "planner-agent",
                            "--proposal-reason",
                            "One slice.",
                        ]
                    ),
                    1,
                )
            self.assertIn("focused source bundle is missing", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())

            with patch(
                "pca_research_agent.cli.CodexHostBridge",
                autospec=True,
            ) as bridge:
                bridge.return_value.propose_focused_plan.side_effect = TypeError(
                    "programming defect"
                )
                with self.assertRaisesRegex(TypeError, "programming defect"):
                    main(
                        [
                            "propose-focused-plan",
                            "--task-id",
                            "task-a",
                            "--decomposition-bundle-id",
                            "decomposition_1111111111111111",
                            "--selections-file",
                            str(valid),
                            "--proposed-by",
                            "planner-agent",
                            "--proposal-reason",
                            "One slice.",
                        ]
                    )


if __name__ == "__main__":
    unittest.main()


def test_recipe_focus_passport_pending_and_explicit_prohibition(tmp_path):
    import copy

    import pytest

    from tests.unit.test_unified_task_plan import READY_CASES, approve, inputs

    for prohibited in (False, True):
        case = copy.deepcopy(next(case for case in READY_CASES if case["id"] == "cohort"))
        if prohibited:
            case["research_intent"]["constraints"].append("DATA_ANALYSIS_PROHIBITED")
        bridge = CodexHostBridge(e2n_runs_root=tmp_path / str(prohibited))
        args, handoff = inputs(bridge, case)
        graph = handoff["question_graph"]
        checkpoint = bridge.research_task_plan(
            **args, scientific_review=approve(graph),
            expected_graph_id=graph["graph_id"], save_checkpoint=True,
        )
        assert checkpoint["status"] == "HOST_CAPABILITY_SELECTION_REQUIRED"
        call = {
            "task_id": args["task_id"],
            "decomposition_bundle_id": checkpoint["planning_checkpoint"]["decomposition_bundle_id"],
            "selections": [{
                "node_id": "dataset_or_cohort__cohort_eligibility",
                "capability_id": "pca.recipe.cohort_selection", "version": "0.1.0",
                "focus_reason": "Test Passport-pending recipe planning.",
            }],
            "proposed_by": "synthetic-planner", "proposal_reason": "Check the focused gate.",
        }
        if prohibited:
            with pytest.raises(FocusedPlanHostBridgeError, match="DATA_ANALYSIS_PROHIBITED"):
                bridge.propose_focused_plan(**call)
        else:
            result = bridge.propose_focused_plan(**call)
            assert result["status"] == "FOCUSED_PLAN_SCIENTIFIC_REVIEW_REQUIRED"


def test_tp53_focus_still_requires_passport(tmp_path):
    import pytest

    from tests.unit.test_unified_task_plan import approve

    text = "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
    graph, _ = _source(text)
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    source = bridge.persist_task_decomposition_bundle(
        text, "tp53-passport", graph.intent.to_dict(),
        [dict(node, selection_reason="Synthetic boundary test.")
         for node in graph.to_dict()["nodes"]],
        approve(graph.to_dict()),
    )
    with pytest.raises(FocusedPlanHostBridgeError, match="DATASET_PASSPORT_REQUIRED"):
        bridge.propose_focused_plan(
            "tp53-passport", source["decomposition_bundle_id"], _selection(graph),
            "synthetic-planner", "Check the focused gate.",
        )
