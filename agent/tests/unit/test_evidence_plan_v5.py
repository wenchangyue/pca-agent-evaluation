from __future__ import annotations

import json
import os
import shutil
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.evidence_plan_candidate import (
    EvidenceAwarePlanCandidateRequest,
    EvidenceCompletionDecisionReference,
)
from pca_research_agent.planning.evidence_plan_v5 import (
    EvidencePlanV5Compiler,
    EvidencePlanV5Error,
    EvidencePlanV5Request,
    EvidencePlanV5Workflow,
    validate_current_evidence_plan_v5,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidencePlanStage,
)
from pca_research_agent.planning.models import (
    ResearchPlanGraph,
    derive_evidence_plan_v5_id,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.runtime import PlanExecutionError, PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from tests.fixtures.legacy_evidence_registry import (
    legacy_evidence_registry,  # noqa: F401 -- registered by pytest for this module only
)
from tests.unit.test_evidence_plan_researcher_approval import (
    MCSPC_REVIEW_ID,
    SPOP_REVIEW_ID,
)
from tests.unit.test_evidence_plan_scientific_review import (
    MCSPC_CANDIDATE_ID,
    SOURCE_TASK,
    SPOP_CANDIDATE_ID,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.usefixtures("legacy_evidence_registry")
SPOP_CHECK_ID = "evidence_plan_researcher_approval_check_7b09961d40d60e941fdf"
SPOP_DECISION_ID = "evidence_plan_researcher_decision_911d0399048653705ac5"
MCSPC_CHECK_ID = "evidence_plan_researcher_approval_check_9a02b8c532c704f7be14"
MCSPC_DECISION_ID = "evidence_plan_researcher_decision_c59ab9f9a84829e5edde"


class EvidencePlanV5Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        shutil.copytree(PROJECT_ROOT / "runs" / SOURCE_TASK, self.root / SOURCE_TASK)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _request(
        self,
        *,
        candidate_id: str = SPOP_CANDIDATE_ID,
        review_id: str = SPOP_REVIEW_ID,
        check_id: str = SPOP_CHECK_ID,
        decision_id: str = SPOP_DECISION_ID,
    ) -> EvidencePlanV5Request:
        packet_path = (
            self.root
            / SOURCE_TASK
            / "evidence_plan_scientific_reviews"
            / candidate_id
            / "evidence_plan_scientific_review_packet.json"
        )
        candidate = json.loads(packet_path.read_text(encoding="utf-8"))["candidate_snapshot"]
        candidate_request = EvidenceAwarePlanCandidateRequest(
            decomposition_bundle_id=candidate["source_question"]["decomposition_bundle_id"],
            evidence_lane=EvidenceLaneProjectionRequest(
                **candidate["evidence_lane_binding"]["request"]
            ),
            decision_references=tuple(
                EvidenceCompletionDecisionReference(
                    stage=EvidencePlanStage(node["stage"]),
                    completion_import_check_id=node["decision_binding"][
                        "completion_import_check_id"
                    ],
                    completion_import_researcher_decision_id=node["decision_binding"][
                        "completion_import_researcher_decision_id"
                    ],
                )
                for node in candidate["nodes"]
            ),
        )
        return EvidencePlanV5Request(
            candidate_request=candidate_request,
            evidence_aware_plan_candidate_id=candidate_id,
            candidate_sha256=candidate["candidate_sha256"],
            evidence_plan_scientific_review_id=review_id,
            evidence_plan_researcher_approval_check_id=check_id,
            evidence_plan_researcher_decision_id=decision_id,
        )

    def test_compile_is_deterministic_and_keeps_all_runtime_authority_closed(self) -> None:
        compiler = EvidencePlanV5Compiler(self.root)
        first = compiler.compile(self._request())
        second = compiler.compile(self._request())
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.schema_version, "5.0.0")
        self.assertFalse(first.can_execute)
        self.assertEqual(len(first.nodes), 5)
        self.assertEqual(len(first.edges), 4)
        for node in first.nodes:
            self.assertEqual(node.work_node_kind, "EVIDENCE_TERMINAL_IMPORT")
            self.assertFalse(node.analysis_attempt_allowed)
            self.assertEqual(node.runtime_status, "NOT_MATERIALIZED")
            self.assertEqual(
                node.approval_status,
                "APPROVED_FOR_PLAN_PERSISTENCE_VALIDATION",
            )
        authority = dict(first.evidence_plan_authorization["authority"])
        self.assertTrue(authority.pop("can_persist_plan"))
        self.assertEqual(set(authority.values()), {False})

    def test_persist_is_immutable_idempotent_and_creates_no_runtime_state(self) -> None:
        workflow = EvidencePlanV5Workflow(self.root)
        request = self._request()
        prepared = workflow.prepare(request)
        plan_id = prepared["plan"]["plan_id"]
        first = workflow.persist(request)
        second = workflow.persist(request)
        current = workflow.load_current(task_id=SOURCE_TASK, plan_id=plan_id)
        self.assertEqual(first["plan"], second["plan"])
        self.assertEqual(current["plan"], first["plan"])
        target = self.root / SOURCE_TASK / "plans" / plan_id
        self.assertEqual(
            {path.name for path in target.iterdir()},
            {"research_plan_graph.json", "artifact_index.json"},
        )
        self.assertFalse((self.root / SOURCE_TASK / "plan_events").exists())
        self.assertFalse((self.root / SOURCE_TASK / "analyses").exists())

    def test_recomputed_tampered_plan_still_fails_current_source_replay(self) -> None:
        plan = EvidencePlanV5Compiler(self.root).compile(self._request())
        payload = plan.to_dict()
        payload["warnings"] = [*payload["warnings"], "UNAUTHORIZED_MUTATION"]
        payload["plan_id"] = "plan_0000000000000000"
        payload["plan_series_id"] = "series_0000000000000000"
        mutated = ResearchPlanGraph.from_dict(payload)
        mutated_id = derive_evidence_plan_v5_id(mutated)
        payload["plan_id"] = mutated_id
        payload["plan_series_id"] = derive_root_plan_series_id(
            task_id=SOURCE_TASK,
            root_plan_id=mutated_id,
        )
        mutated = ResearchPlanGraph.from_dict(payload)
        with self.assertRaisesRegex(
            ResearchPlanStoreError,
            "differs from exact current approved sources",
        ):
            ResearchPlanStore(self.root).persist(mutated)
        self.assertFalse((self.root / SOURCE_TASK / "plans" / mutated_id).exists())

    def test_swapped_series_fails_before_current_source_replay(self) -> None:
        plan = EvidencePlanV5Compiler(self.root).compile(self._request())
        mutated = ResearchPlanGraph.from_dict(
            {**plan.to_dict(), "plan_series_id": "series_0000000000000000"}
        )
        with self.assertRaisesRegex(
            ResearchPlanStoreError,
            "differs from its root identity",
        ):
            ResearchPlanStore(self.root).validate_in_memory(mutated)

    def test_source_tamper_invalidates_a_previously_persisted_current_plan(self) -> None:
        workflow = EvidencePlanV5Workflow(self.root)
        request = self._request()
        persisted = workflow.persist(request)
        plan_id = persisted["plan"]["plan_id"]
        decision_path = (
            self.root
            / SOURCE_TASK
            / "evidence_plan_researcher_decisions"
            / SPOP_CHECK_ID
            / "evidence_plan_researcher_decision.json"
        )
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        decision["decision_reason"] = "tampered"
        decision_path.write_text(
            json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.chmod(decision_path, 0o600)
        with self.assertRaises(EvidencePlanV5Error):
            workflow.load_current(task_id=SOURCE_TASK, plan_id=plan_id)

    def test_non_private_plan_file_fails_closed(self) -> None:
        workflow = EvidencePlanV5Workflow(self.root)
        persisted = workflow.persist(self._request())
        plan_id = persisted["plan"]["plan_id"]
        plan_path = self.root / SOURCE_TASK / "plans" / plan_id / "research_plan_graph.json"
        os.chmod(plan_path, 0o644)
        with self.assertRaisesRegex(EvidencePlanV5Error, "noncanonical or unsafe"):
            workflow.load_current(task_id=SOURCE_TASK, plan_id=plan_id)

    def test_symlinked_plan_file_fails_closed(self) -> None:
        workflow = EvidencePlanV5Workflow(self.root)
        persisted = workflow.persist(self._request())
        plan_id = persisted["plan"]["plan_id"]
        plan_path = self.root / SOURCE_TASK / "plans" / plan_id / "research_plan_graph.json"
        original = plan_path.with_name("research_plan_graph.original.json")
        plan_path.rename(original)
        plan_path.symlink_to(original.name)
        with self.assertRaisesRegex(EvidencePlanV5Error, "noncanonical or unsafe"):
            workflow.load_current(task_id=SOURCE_TASK, plan_id=plan_id)

    def test_symlinked_plans_directory_is_rejected_without_chmod_side_effect(self) -> None:
        external = self.root.parent / "external-plans"
        external.mkdir(mode=0o755)
        os.chmod(external, 0o755)
        plans_root = self.root / SOURCE_TASK / "plans"
        shutil.rmtree(plans_root)
        plans_root.symlink_to(external, target_is_directory=True)
        with self.assertRaisesRegex(EvidencePlanV5Error, "plans directory.*unsafe"):
            EvidencePlanV5Workflow(self.root).persist(self._request())
        self.assertEqual(external.stat().st_mode & 0o777, 0o755)

    def test_analysis_runtime_cannot_start_an_evidence_import_node(self) -> None:
        workflow = EvidencePlanV5Workflow(self.root)
        persisted = workflow.persist(self._request())
        plan = ResearchPlanGraph.from_dict(persisted["plan"])
        with self.assertRaisesRegex(PlanExecutionError, "not executable"):
            PlanExecutionStore(self.root).start_attempt(
                plan=plan,
                work_node_id=plan.nodes[0].work_node_id,
            )
        self.assertFalse((self.root / SOURCE_TASK / "plan_events").exists())
        self.assertFalse((self.root / SOURCE_TASK / "analyses").exists())

    def test_two_approved_branches_compile_to_distinct_root_series(self) -> None:
        compiler = EvidencePlanV5Compiler(self.root)
        spop = compiler.compile(self._request())
        mcspc = compiler.compile(
            self._request(
                candidate_id=MCSPC_CANDIDATE_ID,
                review_id=MCSPC_REVIEW_ID,
                check_id=MCSPC_CHECK_ID,
                decision_id=MCSPC_DECISION_ID,
            )
        )
        self.assertNotEqual(spop.plan_id, mcspc.plan_id)
        self.assertNotEqual(spop.plan_series_id, mcspc.plan_series_id)
        shared_ids = {node.work_node_id for node in spop.nodes[:3]}
        self.assertEqual(
            shared_ids,
            {node.work_node_id for node in mcspc.nodes[:3]},
        )
        self.assertEqual(
            {node.work_node_id for node in spop.nodes[3:]}
            & {node.work_node_id for node in mcspc.nodes[3:]},
            set(),
        )

    def test_cross_bound_candidate_and_decision_fail_current_replay(self) -> None:
        cross_bound = self._request(
            check_id=MCSPC_CHECK_ID,
            decision_id=MCSPC_DECISION_ID,
        )
        with self.assertRaisesRegex(EvidencePlanV5Error, "CURRENT_APPROVAL_REPLAY_FAILED"):
            EvidencePlanV5Compiler(self.root).compile(cross_bound)

    def test_authority_escalation_and_malformed_request_fail_with_domain_error(self) -> None:
        request = self._request()
        compiler = EvidencePlanV5Compiler(self.root)
        current = compiler._approval_gate.load_current_decision(
            request=request.candidate_request,
            evidence_aware_plan_candidate_id=request.evidence_aware_plan_candidate_id,
            candidate_sha256=request.candidate_sha256,
            evidence_plan_scientific_review_id=(request.evidence_plan_scientific_review_id),
            evidence_plan_researcher_approval_check_id=(
                request.evidence_plan_researcher_approval_check_id
            ),
            evidence_plan_researcher_decision_id=(request.evidence_plan_researcher_decision_id),
        )
        escalated = deepcopy(current)
        escalated["researcher_decision"]["authority"]["can_execute"] = True
        with (
            patch.object(
                compiler._approval_gate,
                "load_current_decision",
                return_value=escalated,
            ),
            self.assertRaisesRegex(EvidencePlanV5Error, "does not authorize"),
        ):
            compiler.compile(request)

        plan = compiler.compile(request)
        authorization = deepcopy(plan.evidence_plan_authorization)
        del authorization["persistence_request"]["candidate_sha256"]
        malformed = replace(plan, evidence_plan_authorization=authorization)
        with self.assertRaisesRegex(EvidencePlanV5Error, "request is invalid"):
            validate_current_evidence_plan_v5(self.root, malformed)

    def test_concurrent_identical_persistence_converges(self) -> None:
        workflow = EvidencePlanV5Workflow(self.root)
        request = self._request()
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: workflow.persist(request), range(2)))
        self.assertEqual(results[0]["plan"], results[1]["plan"])
        plan_id = results[0]["plan"]["plan_id"]
        self.assertEqual(
            len(list((self.root / SOURCE_TASK / "plans" / plan_id).iterdir())),
            2,
        )

    def test_stale_v5_root_does_not_break_analysis_plan_enumeration(self) -> None:
        workflow = EvidencePlanV5Workflow(self.root)
        plan = EvidencePlanV5Compiler(self.root).compile(self._request())
        legacy = replace(
            plan,
            schema_version="1.0.0",
            plan_id="plan_1111111111111111",
            plan_series_id=None,
            evidence_plan_authorization=None,
        )
        store = ResearchPlanStore(self.root)
        store.persist(legacy)
        workflow.persist(self._request())
        decision_path = (
            self.root
            / SOURCE_TASK
            / "evidence_plan_researcher_decisions"
            / SPOP_CHECK_ID
            / "evidence_plan_researcher_decision.json"
        )
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        decision["decision_reason"] = "tampered"
        decision_path.write_text(
            json.dumps(decision, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.chmod(decision_path, 0o600)
        self.assertEqual(
            [item.plan_id for item in store.plans(task_id=SOURCE_TASK)],
            [legacy.plan_id],
        )

    def test_host_surface_prepares_persists_and_replays_the_same_plan(self) -> None:
        request = self._request()
        candidate_payload = request.to_dict()["candidate_request"]
        arguments = (
            candidate_payload,
            request.evidence_aware_plan_candidate_id,
            request.candidate_sha256,
            request.evidence_plan_scientific_review_id,
            request.evidence_plan_researcher_approval_check_id,
            request.evidence_plan_researcher_decision_id,
        )
        with patch("pca_research_agent.host_bridge._runs_root", return_value=self.root):
            prepared = CodexHostBridge.prepare_evidence_plan_v5_persistence(*arguments)
            persisted = CodexHostBridge.persist_evidence_plan_v5(*arguments)
            current = CodexHostBridge.get_current_evidence_plan_v5(
                SOURCE_TASK,
                persisted["plan"]["plan_id"],
            )
        self.assertEqual(prepared["plan"], persisted["plan"])
        self.assertEqual(persisted["plan"], current["plan"])


if __name__ == "__main__":
    unittest.main()
