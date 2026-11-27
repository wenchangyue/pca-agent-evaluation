from __future__ import annotations

import gc
import json
import os
import shutil
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from pca_research_agent import mcp_server
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.evidence_plan_researcher_approval import (
    APPROVAL_CHECKS,
    EvidencePlanResearcherApprovalError,
    EvidencePlanResearcherApprovalGate,
)
from tests.fixtures.legacy_evidence_registry import (
    legacy_evidence_registry,  # noqa: F401 -- registered by pytest for this module only
)
from tests.unit.test_evidence_plan_scientific_review import (
    MCSPC_CANDIDATE_ID,
    MCSPC_CANDIDATE_SHA256,
    SOURCE_TASK,
    SPOP_CANDIDATE_ID,
    SPOP_CANDIDATE_SHA256,
    _mcspc_request,
    _spop_request,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.usefixtures("legacy_evidence_registry")
SPOP_REVIEW_ID = "evidence_plan_scientific_review_da2bb131d01049ac1519"
MCSPC_REVIEW_ID = "evidence_plan_scientific_review_c056c1747dd82d703c32"


class EvidencePlanResearcherApprovalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name) / "runs"
        shutil.copytree(
            PROJECT_ROOT / "runs" / SOURCE_TASK,
            self.root / SOURCE_TASK,
            ignore=shutil.ignore_patterns(
                "evidence_plan_researcher_approval_checks",
                "evidence_plan_researcher_decisions",
                "plans",
                "plan_events",
                ".evidence_plan_researcher_approval_checks.lock",
                ".evidence_plan_researcher_decisions.lock",
            ),
        )
        self.request = _spop_request()
        self.gate = EvidencePlanResearcherApprovalGate(
            self.root,
            now=lambda: datetime(2026, 8, 12, 2, 0, tzinfo=UTC),
        )

    def tearDown(self) -> None:
        del self.gate
        del self.request
        self._temporary.cleanup()
        gc.collect()

    def _prepare(self) -> dict[str, object]:
        return self.gate.prepare(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
            evidence_plan_scientific_review_id=SPOP_REVIEW_ID,
        )

    def _decide(
        self,
        *,
        action: str = "APPROVE_FOR_PLAN_PERSISTENCE_VALIDATION",
        researcher_id: str = "wenchang-yue",
        capabilities: list[str] | None = None,
        reason: str = "I reviewed the exact candidate and approve this bounded next step.",
        **overrides: bool,
    ) -> dict[str, object]:
        prepared = self._prepare()
        if capabilities is None:
            capabilities = (
                prepared["approval_packet"]["experimental_capabilities"]
                if action == "APPROVE_FOR_PLAN_PERSISTENCE_VALIDATION"
                else []
            )
        attestations = {
            "reviewed_exact_candidate_and_scientific_review": True,
            "reviewed_all_five_work_nodes": True,
            "reviewed_all_experimental_capabilities": True,
            "confirms_current_state_revalidation_required": True,
            "confirms_claim_truth_and_full_text_risk_of_bias_not_assessed": True,
            "confirms_no_plan_persistence_or_execution_authority": True,
        }
        attestations.update(overrides)
        return self.gate.decide(
            request=self.request,
            evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
            candidate_sha256=SPOP_CANDIDATE_SHA256,
            evidence_plan_scientific_review_id=SPOP_REVIEW_ID,
            evidence_plan_researcher_approval_check_id=prepared["check"][
                "evidence_plan_researcher_approval_check_id"
            ],
            action=action,
            researcher_id=researcher_id,
            decision_reason=reason,
            approved_experimental_capabilities=capabilities,
            **attestations,
        )

    def test_prepare_persists_exact_current_check_and_keeps_authority_closed(self) -> None:
        result = self._prepare()
        packet = result["approval_packet"]
        check = result["check"]
        self.assertEqual(result["status"], "RESEARCHER_PLAN_DECISION_REQUIRED")
        self.assertEqual(
            [item["check"] for item in check["checks"]],
            list(APPROVAL_CHECKS),
        )
        self.assertTrue(check["eligible_for_explicit_researcher_decision"])
        self.assertTrue(check["authority"]["can_request_explicit_researcher_decision"])
        downstream = dict(check["authority"])
        downstream.pop("can_request_explicit_researcher_decision")
        self.assertEqual(set(downstream.values()), {False})
        self.assertEqual(len(packet["work_nodes"]), 5)
        self.assertEqual(len(packet["experimental_capabilities"]), 5)
        self.assertEqual(
            packet["source_review_admission"]["admission_rule"],
            "EXACT_V0_1_APPROVED_REVIEW_TRANSITION_REPLAY",
        )
        target = (
            self.root / SOURCE_TASK / "evidence_plan_researcher_approval_checks" / SPOP_CANDIDATE_ID
        )
        self.assertEqual(
            {path.name for path in target.iterdir()},
            {
                "evidence_plan_researcher_approval_packet.json",
                "evidence_plan_researcher_approval_check.json",
                "artifact_index.json",
            },
        )
        repeated = self._prepare()
        self.assertEqual(repeated["check"], check)
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())
        self.assertFalse((self.root / SOURCE_TASK / "plan_events").exists())

    def test_explicit_approval_is_immutable_but_grants_no_plan_authority(self) -> None:
        result = self._decide()
        decision = result["researcher_decision"]
        self.assertEqual(
            decision["status"],
            "RESEARCHER_APPROVED_FOR_PLAN_PERSISTENCE_VALIDATION",
        )
        self.assertEqual(
            decision["next_stage"],
            "IMPLEMENT_RESEARCH_PLAN_GRAPH_V5_PERSISTENCE",
        )
        self.assertTrue(decision["authority"]["can_request_plan_persistence_validation"])
        downstream = dict(decision["authority"])
        downstream.pop("can_request_plan_persistence_validation")
        self.assertEqual(set(downstream.values()), {False})
        self.assertFalse((self.root / SOURCE_TASK / "plans").exists())
        repeated = self._decide()
        self.assertEqual(repeated["researcher_decision"], decision)
        with self.assertRaisesRegex(
            EvidencePlanResearcherApprovalError,
            "different final decision",
        ):
            self._decide(
                action="REJECT_PLAN_CANDIDATE",
                reason="I reject this exact candidate.",
            )

    def test_revision_and_rejection_cannot_approve_experimental_capabilities(self) -> None:
        revision = self._decide(
            action="REQUEST_PLAN_CANDIDATE_REVISION",
            reason="Revise the candidate before any Plan persistence work.",
        )
        self.assertEqual(
            revision["researcher_decision"]["next_stage"],
            "REBUILD_EVIDENCE_PLAN_CANDIDATE",
        )
        self.assertEqual(
            revision["researcher_decision"]["approved_experimental_capabilities"],
            [],
        )

    def test_human_input_validation_fails_closed(self) -> None:
        packet = self._prepare()["approval_packet"]
        capabilities = packet["experimental_capabilities"]
        cases = (
            {"researcher_id": "claude-opus"},
            {"capabilities": capabilities[:-1]},
            {"reviewed_all_five_work_nodes": False},
        )
        for case in cases:
            with self.subTest(case=case), self.assertRaises(EvidencePlanResearcherApprovalError):
                self._decide(**case)

    def test_wrong_source_identity_creates_no_check(self) -> None:
        with self.assertRaises(EvidencePlanResearcherApprovalError):
            self.gate.prepare(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256="0" * 64,
                evidence_plan_scientific_review_id=SPOP_REVIEW_ID,
            )
        self.assertFalse(
            (self.root / SOURCE_TASK / "evidence_plan_researcher_approval_checks").exists()
        )

    def test_tampered_index_or_noncanonical_decision_fails_replay(self) -> None:
        result = self._decide()
        check_id = result["researcher_decision"]["evidence_plan_researcher_approval_check_id"]
        decision_id = result["researcher_decision"]["evidence_plan_researcher_decision_id"]
        index_path = (
            self.root
            / SOURCE_TASK
            / "evidence_plan_researcher_decisions"
            / check_id
            / "artifact_index.json"
        )
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        payload["files"][0]["sha256"] = "0" * 64
        index_path.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        os.chmod(index_path, 0o600)
        with self.assertRaises(EvidencePlanResearcherApprovalError):
            self.gate.load_current_decision(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                evidence_plan_scientific_review_id=SPOP_REVIEW_ID,
                evidence_plan_researcher_approval_check_id=check_id,
                evidence_plan_researcher_decision_id=decision_id,
            )

    def test_concurrent_identical_decisions_converge(self) -> None:
        self._prepare()
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: self._decide(), range(2)))
        ids = {
            result["researcher_decision"]["evidence_plan_researcher_decision_id"]
            for result in results
        }
        self.assertEqual(len(ids), 1)

    def test_check_replays_after_writer_environment_value_is_unset(self) -> None:
        with patch.dict(os.environ, {"NCBI_EMAIL": "writer@example.org"}):
            prepared = self._prepare()
        with patch.dict(os.environ, {}, clear=True):
            loaded = self.gate.load_current_check(
                request=self.request,
                evidence_aware_plan_candidate_id=SPOP_CANDIDATE_ID,
                candidate_sha256=SPOP_CANDIDATE_SHA256,
                evidence_plan_scientific_review_id=SPOP_REVIEW_ID,
                evidence_plan_researcher_approval_check_id=prepared["check"][
                    "evidence_plan_researcher_approval_check_id"
                ],
            )
        self.assertEqual(loaded["check"], prepared["check"])

    def test_mcspc_review_builds_a_distinct_exact_check(self) -> None:
        result = self.gate.prepare(
            request=_mcspc_request(),
            evidence_aware_plan_candidate_id=MCSPC_CANDIDATE_ID,
            candidate_sha256=MCSPC_CANDIDATE_SHA256,
            evidence_plan_scientific_review_id=MCSPC_REVIEW_ID,
        )
        self.assertEqual(
            result["approval_packet"]["evidence_aware_plan_candidate_id"],
            MCSPC_CANDIDATE_ID,
        )
        self.assertNotEqual(
            result["check"]["evidence_plan_researcher_approval_check_id"],
            self._prepare()["check"]["evidence_plan_researcher_approval_check_id"],
        )

    def test_host_and_mcp_surfaces_use_strict_candidate_payload(self) -> None:
        payload = {
            "decomposition_bundle_id": self.request.decomposition_bundle_id,
            "evidence_lane": asdict(self.request.evidence_lane),
            "decision_references": [
                {
                    "stage": reference.stage.value,
                    "completion_import_check_id": (reference.completion_import_check_id),
                    "completion_import_researcher_decision_id": (
                        reference.completion_import_researcher_decision_id
                    ),
                }
                for reference in self.request.decision_references
            ],
        }
        with patch("pca_research_agent.host_bridge._runs_root", return_value=self.root):
            result = CodexHostBridge.prepare_evidence_plan_researcher_approval(
                payload,
                SPOP_CANDIDATE_ID,
                SPOP_CANDIDATE_SHA256,
                SPOP_REVIEW_ID,
            )
        self.assertEqual(result["status"], "RESEARCHER_PLAN_DECISION_REQUIRED")
        invalid = dict(payload)
        invalid["unknown"] = True
        with self.assertRaisesRegex(ValueError, "missing or unknown fields"):
            CodexHostBridge.prepare_evidence_plan_researcher_approval(
                invalid,
                SPOP_CANDIDATE_ID,
                SPOP_CANDIDATE_SHA256,
                SPOP_REVIEW_ID,
            )
        self.assertTrue(
            {
                "prepare_evidence_plan_researcher_approval",
                "confirm_evidence_plan_researcher_decision",
                "get_current_evidence_plan_researcher_approval_check",
                "get_current_evidence_plan_researcher_decision",
                "prepare_evidence_plan_v5_persistence",
                "persist_evidence_plan_v5",
                "get_current_evidence_plan_v5",
            }.issubset(mcp_server.mcp._tool_manager._tools)
        )


if __name__ == "__main__":
    unittest.main()
