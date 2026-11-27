from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import jsonschema

from pca_research_agent.updates.lifelines_profile import (
    _compare_public_absolute_v1,
    _compare_public_relative_v2,
)
from pca_research_agent.updates.models import (
    ArtifactReference,
    HumanDecision,
    UpdateKind,
    VerifierResult,
    VerifierStatus,
    VerifierVisibility,
)
from pca_research_agent.updates.service import (
    CandidateBuilder,
    CandidateReviewService,
    ControlledUpdateError,
    ControlledUpdateEvaluator,
    ProfileExecution,
    PromotionDecisionService,
)
from pca_research_agent.updates.store import (
    CandidateUpdateStore,
    CandidateUpdateStoreError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FakeProfile:
    profile_id = "fake_profile"

    def __init__(self, *, passed: bool) -> None:
        self._passed = passed

    def contract_sha256(self, *, project_root: Path) -> str:
        del project_root
        return "c" * 64

    def run(
        self,
        *,
        proposal,
        attempt_directory,
        project_root,
        runs_root,
        hidden_input,
        hidden_reference,
    ) -> ProfileExecution:
        del proposal, project_root, runs_root, hidden_input, hidden_reference
        attempt_directory.mkdir(parents=True, exist_ok=False)
        lock = attempt_directory / "requirements.lock.txt"
        wheel = attempt_directory / "candidate.whl"
        lock.write_text("candidate==1.0.0\n", encoding="utf-8")
        wheel.write_bytes(b"candidate")
        return ProfileExecution(
            package_lock_path=lock,
            candidate_distribution_path=wheel,
            verifier_results=(
                VerifierResult(
                    verifier_id="public",
                    visibility=VerifierVisibility.PUBLIC,
                    status=(
                        VerifierStatus.PASS if self._passed else VerifierStatus.FAIL
                    ),
                    summary="Public verifier result.",
                    output_sha256="1" * 64,
                    metrics={"diagnostic": "visible"},
                ),
                VerifierResult(
                    verifier_id="hidden",
                    visibility=VerifierVisibility.HIDDEN,
                    status=(
                        VerifierStatus.PASS if self._passed else VerifierStatus.FAIL
                    ),
                    summary="Hidden verifier result.",
                    output_sha256="2" * 64,
                    metrics={"secret_value": 42},
                ),
            ),
            unresolved_risks=("Human review remains required.",),
        )


class CapabilityUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runs_root = self.root / "runs"
        self.project_root = self.root / "project"
        registry = self.project_root / "registry" / "capabilities"
        registry.mkdir(parents=True)
        (registry / "classes.json").write_text('{"version":"test"}\n', encoding="utf-8")
        (registry / "tp53_pfs_survival.json").write_text(
            (
                PROJECT_ROOT
                / "registry"
                / "capabilities"
                / "tp53_pfs_survival.json"
            ).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        self.store = CandidateUpdateStore(self.runs_root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _proposal(self, *, max_attempts: int = 2) -> dict[str, object]:
        return CandidateBuilder(store=self.store).propose(
            task_id="update-test",
            submitted_by="maintainer",
            update_kind=UpdateKind.TOOL_ADDITION,
            target_capability_id="pca.survival.tp53_pfs",
            current_capability_version="0.1.0",
            proposed_capability_version="0.2.0-candidate.1",
            candidate_name="Candidate cross-check",
            package_name="candidate",
            package_version="1.0.0",
            package_index_url="https://pypi.org/pypi/candidate/1.0.0/json",
            distribution_filename="candidate-1.0.0-py3-none-any.whl",
            distribution_sha256="a" * 64,
            declared_license="MIT",
            source_url="https://example.org/candidate",
            purpose="Cross-check one registered analysis.",
            expected_benefits=("Independent implementation.",),
            known_risks=("Additional dependency.",),
            verifier_profile_id="fake_profile",
            verifier_profile_sha256="c" * 64,
            baseline_artifacts=(
                ArtifactReference(
                    relative_path="baseline/input.csv",
                    sha256="b" * 64,
                ),
            ),
            max_attempts=max_attempts,
        )

    def test_passing_candidate_requires_separate_human_decision(self) -> None:
        proposal_bundle = self._proposal()
        proposal = proposal_bundle["proposal"]
        self.assertEqual(proposal["status"], "PROPOSED")
        self.assertFalse(proposal["can_write_production_registry"])

        evaluator = ControlledUpdateEvaluator(
            store=self.store,
            project_root=self.project_root,
            profiles=(_FakeProfile(passed=True),),
        )
        bundle = evaluator.evaluate(
            task_id="update-test",
            candidate_id=proposal["candidate_id"],
            hidden_input=self.root / "hidden.csv",
            hidden_reference=self.root / "hidden.json",
        )
        evaluation = bundle["evaluation"]
        self.assertEqual(evaluation["status"], "PROMOTION_PENDING")
        self.assertTrue(evaluation["can_request_human_decision"])
        self.assertFalse(evaluation["can_write_production_registry"])
        hidden = next(
            item
            for item in evaluation["verifier_results"]
            if item["visibility"] == "HIDDEN"
        )
        self.assertEqual(hidden["metrics"], {})

        review = CandidateReviewService(
            store=self.store,
            project_root=self.project_root,
        ).prepare(
            task_id="update-test",
            candidate_id=proposal["candidate_id"],
            attempt_id=evaluation["attempt_id"],
        )["review"]
        self.assertEqual(
            review["recommendation"],
            "CONSIDER_OPTIONAL_VERIFIER_ONLY",
        )
        self.assertFalse(review["can_write_production_registry"])
        review_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "capability_update_review.schema.json"
            ).read_text(encoding="utf-8")
        )
        jsonschema.validate(review, review_schema)

        decision = PromotionDecisionService(store=self.store).record(
            task_id="update-test",
            candidate_id=proposal["candidate_id"],
            attempt_id=evaluation["attempt_id"],
            review_id=review["review_id"],
            decided_by="human-reviewer",
            decision=HumanDecision.APPROVE,
            justification="All fixed verifiers passed; authorize a separate Registry PR.",
        )["decision"]
        self.assertEqual(decision["status"], "APPROVED")
        self.assertTrue(decision["authorizes_registry_change"])
        self.assertFalse(decision["registry_change_completed"])
        decision_schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "capability_update_decision.schema.json"
            ).read_text(encoding="utf-8")
        )
        jsonschema.validate(decision, decision_schema)
        registry = self.project_root / "registry" / "capabilities" / "classes.json"
        self.assertEqual(registry.read_text(encoding="utf-8"), '{"version":"test"}\n')

    def test_failed_candidate_cannot_be_approved(self) -> None:
        proposal = self._proposal()["proposal"]
        bundle = ControlledUpdateEvaluator(
            store=self.store,
            project_root=self.project_root,
            profiles=(_FakeProfile(passed=False),),
        ).evaluate(
            task_id="update-test",
            candidate_id=proposal["candidate_id"],
            hidden_input=self.root / "hidden.csv",
            hidden_reference=self.root / "hidden.json",
        )
        evaluation = bundle["evaluation"]
        self.assertEqual(evaluation["status"], "BLOCKED")
        review = CandidateReviewService(
            store=self.store,
            project_root=self.project_root,
        ).prepare(
            task_id="update-test",
            candidate_id=proposal["candidate_id"],
            attempt_id=evaluation["attempt_id"],
        )["review"]
        with self.assertRaisesRegex(ControlledUpdateError, "cannot be approved"):
            PromotionDecisionService(store=self.store).record(
                task_id="update-test",
                candidate_id=proposal["candidate_id"],
                attempt_id=evaluation["attempt_id"],
                review_id=review["review_id"],
                decided_by="human-reviewer",
                decision=HumanDecision.APPROVE,
                justification="Attempted approval.",
            )

    def test_attempt_budget_and_tamper_detection(self) -> None:
        proposal = self._proposal(max_attempts=1)["proposal"]
        evaluator = ControlledUpdateEvaluator(
            store=self.store,
            project_root=self.project_root,
            profiles=(_FakeProfile(passed=False),),
        )
        evaluator.evaluate(
            task_id="update-test",
            candidate_id=proposal["candidate_id"],
            hidden_input=self.root / "hidden.csv",
            hidden_reference=self.root / "hidden.json",
        )
        with self.assertRaisesRegex(ControlledUpdateError, "budget"):
            evaluator.evaluate(
                task_id="update-test",
                candidate_id=proposal["candidate_id"],
                hidden_input=self.root / "hidden.csv",
                hidden_reference=self.root / "hidden.json",
            )

        proposal_path = (
            self.runs_root
            / "update-test"
            / "capability_updates"
            / proposal["candidate_id"]
            / "proposal.json"
        )
        proposal_path.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(
            CandidateUpdateStoreError,
            "integrity",
        ):
            self.store.load_proposal(
                task_id="update-test",
                candidate_id=proposal["candidate_id"],
            )

    def test_verifier_profile_hash_mismatch_blocks_execution(self) -> None:
        proposal = self._proposal()["proposal"]

        class _ChangedProfile(_FakeProfile):
            def contract_sha256(self, *, project_root: Path) -> str:
                del project_root
                return "d" * 64

        evaluator = ControlledUpdateEvaluator(
            store=self.store,
            project_root=self.project_root,
            profiles=(_ChangedProfile(passed=True),),
        )
        with self.assertRaisesRegex(ControlledUpdateError, "differs"):
            evaluator.evaluate(
                task_id="update-test",
                candidate_id=proposal["candidate_id"],
                hidden_input=self.root / "hidden.csv",
                hidden_reference=self.root / "hidden.json",
            )

    def test_proposal_and_evaluation_match_schemas(self) -> None:
        proposal = self._proposal()["proposal"]
        evaluation = ControlledUpdateEvaluator(
            store=self.store,
            project_root=self.project_root,
            profiles=(_FakeProfile(passed=True),),
        ).evaluate(
            task_id="update-test",
            candidate_id=proposal["candidate_id"],
            hidden_input=self.root / "hidden.csv",
            hidden_reference=self.root / "hidden.json",
        )["evaluation"]
        for payload, name in (
            (proposal, "capability_update_candidate.schema.json"),
            (evaluation, "capability_update_evaluation.schema.json"),
        ):
            schema = json.loads(
                (PROJECT_ROOT / "schemas" / name).read_text(encoding="utf-8")
            )
            jsonschema.validate(payload, schema)

    def test_public_tolerance_revision_is_scale_aware_and_bounded(self) -> None:
        reference = {
            "n_total": 494,
            "events_total": 93,
            "adjusted_n": 487,
            "adjusted_events": 92,
            "primary_hazard_ratio": 2.04137289212336,
            "primary_ci_low": 1.24401738008179,
            "primary_ci_high": 3.34979506831499,
            "primary_wald_p": 0.00474243795922738,
            "adjusted_tp53_hazard_ratio": 1.76210260427905,
            "adjusted_tp53_ci_low": 1.06784690607152,
            "adjusted_tp53_ci_high": 2.90772541490047,
            "adjusted_tp53_wald_p": 0.0266339123286056,
        }
        observed = {
            **reference,
            "primary_hazard_ratio": 2.0415028944777087,
            "primary_ci_low": 1.244107734370095,
            "primary_ci_high": 3.349978424714987,
            "primary_wald_p": 0.004746919821954219,
        }
        self.assertFalse(_compare_public_absolute_v1(observed, reference)[0])
        self.assertTrue(_compare_public_relative_v2(observed, reference)[0])
        observed["primary_hazard_ratio"] = 2.05
        self.assertFalse(_compare_public_relative_v2(observed, reference)[0])


if __name__ == "__main__":
    unittest.main()
