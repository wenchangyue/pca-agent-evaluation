from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import jsonschema

from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.claim_direction import (
    PubMedClaimDirectionWorkflow,
)
from pca_research_agent.evidence.explicit_claim import (
    ExplicitClaimBindingError,
    ExplicitClaimBindingStore,
    PubMedExplicitClaimBindingWorkflow,
    load_approved_explicit_claim,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_claim_direction_screening import (
    PMID,
    SECOND_PMID,
    TARGET_CLAIM,
    _approved_relevance,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PROVENANCE = {
    "provider": "OpenAI",
    "model": "gpt-5.6-sol",
    "mode": "CODEX_HOST",
    "reasoning_effort": "high",
}


def _prepare_binding(
    root: Path,
    *,
    task_id: str,
    attempt_label: str = "initial",
    include_second_relevant_record: bool = False,
) -> tuple[PubMedExplicitClaimBindingWorkflow, tuple[str, str], str]:
    source = _approved_relevance(
        root,
        task_id=task_id,
        include_second_relevant_record=include_second_relevant_record,
    )
    workflow = PubMedExplicitClaimBindingWorkflow(runs_root=root)
    prepared = workflow.prepare(
        task_id=task_id,
        relevance_workflow_id=source[0],
        relevance_screening_id=source[1],
        attempt_label=attempt_label,
    )
    workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
    return workflow, source, workflow_id


def _proposal(
    workflow_id: str,
    *,
    target_claim: str = TARGET_CLAIM,
    candidate_id: str = "candidate_01",
    source_pmids: list[str] | None = None,
) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "model_provenance": MODEL_PROVENANCE,
        "claims": [
            {
                "candidate_id": candidate_id,
                "target_claim": target_claim,
                "scope_statement": "Prostate cancer progression in the indexed cohort.",
                "rationale": "This formulation is testable against relevant abstracts.",
                "source_pmids": source_pmids or [PMID],
                "truth_status": "UNASSESSED",
            }
        ],
    }


def _review(
    workflow_id: str,
    *,
    action: str = "AGREE",
    final_target_claim: str | None = TARGET_CLAIM,
    candidate_id: str = "candidate_01",
    scope_statement: str = "Prostate cancer progression in the indexed cohort.",
    source_pmids: list[str] | None = None,
) -> dict[str, object]:
    reviewed_pmids = source_pmids or [PMID]
    return {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "independent_review": True,
        "model_provenance": MODEL_PROVENANCE,
        "claims": [
            {
                "candidate_id": candidate_id,
                "action": action,
                "final_target_claim": final_target_claim,
                "scope_statement": (None if action == "BLOCK" else scope_statement),
                "source_pmids": [] if action == "BLOCK" else reviewed_pmids,
                "direction_screening_fit": action != "BLOCK",
                "rationale": "The formulation was independently reviewed.",
                "truth_status": "UNASSESSED",
            }
        ],
    }


def _approve_binding(
    root: Path,
    *,
    task_id: str,
    attempt_label: str = "initial",
) -> tuple[dict[str, object], tuple[str, str]]:
    workflow, source, workflow_id = _prepare_binding(
        root,
        task_id=task_id,
        attempt_label=attempt_label,
    )
    workflow.submit_proposal(
        task_id=task_id,
        workflow_id=workflow_id,
        explicit_claim_proposal=_proposal(workflow_id),
    )
    result = workflow.finalize_review(
        task_id=task_id,
        workflow_id=workflow_id,
        explicit_claim_review=_review(workflow_id),
    )
    return result["explicit_claim_binding_manifest"], source


def _write_rehashed_events(path: Path, payloads: list[dict[str, object]]) -> None:
    previous_event_id: str | None = None
    lines: list[str] = []
    for sequence, payload in enumerate(payloads, start=1):
        payload["sequence"] = sequence
        payload["previous_event_id"] = previous_event_id
        unsigned = dict(payload)
        unsigned.pop("event_id", None)
        digest = hashlib.sha256(
            json.dumps(
                unsigned,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()[:16]
        event_id = f"event_{digest}"
        payload["event_id"] = event_id
        previous_event_id = event_id
        lines.append(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class ExplicitClaimBindingTests(unittest.TestCase):
    def test_approved_binding_is_auditable_but_does_not_assess_truth(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-approved"
            manifest, _ = _approve_binding(root, task_id=task_id)
            claim = manifest["claims"][0]

            self.assertEqual(manifest["status"], "APPROVED")
            self.assertEqual(manifest["approved_claim_count"], 1)
            self.assertTrue(manifest["can_enter_claim_direction_screening"])
            self.assertFalse(manifest["claim_truth_assessed"])
            self.assertFalse(manifest["can_enter_claim_ledger"])
            self.assertEqual(claim["truth_status"], "UNASSESSED")

            store = ExplicitClaimBindingStore(root)
            loaded = store.load_manifest(
                task_id=task_id,
                workflow_id=manifest["workflow_id"],
                claim_binding_id=manifest["claim_binding_id"],
            )
            self.assertEqual(loaded, manifest)
            for artifact_type, schema_name in (
                ("explicit_claim_context", "explicit_claim_context.schema.json"),
                ("explicit_claim_proposal", "explicit_claim_proposal.schema.json"),
                ("explicit_claim_review", "explicit_claim_review.schema.json"),
            ):
                payload = store.load_stage(
                    task_id=task_id,
                    workflow_id=manifest["workflow_id"],
                    artifact_type=artifact_type,
                )
                schema = json.loads((PROJECT_ROOT / "schemas" / schema_name).read_text())
                jsonschema.validate(payload, schema)
            manifest_schema = json.loads(
                (
                    PROJECT_ROOT / "schemas" / "explicit_claim_binding_manifest.schema.json"
                ).read_text()
            )
            jsonschema.validate(manifest, manifest_schema)
            events = RunEventStore(root).events(
                task_id=task_id,
                workflow_id=manifest["workflow_id"],
            )
            run_event_schema = json.loads(
                (PROJECT_ROOT / "schemas" / "run_event.schema.json").read_text()
            )
            for event in events:
                jsonschema.validate(event.to_dict(), run_event_schema)
            stages = [event.stage for event in events]
            self.assertEqual(
                stages,
                [
                    RunStage.RELEVANCE_APPROVED,
                    RunStage.EXPLICIT_CLAIM_PROPOSED,
                    RunStage.EXPLICIT_CLAIM_CHECKED,
                    RunStage.EXPLICIT_CLAIM_REVIEWED,
                    RunStage.APPROVED,
                ],
            )

    def test_rewrite_uses_reviewed_text_for_claim_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-rewrite"
            workflow, _, workflow_id = _prepare_binding(
                root,
                task_id=task_id,
                include_second_relevant_record=True,
            )
            review_request = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_proposal=_proposal(
                    workflow_id,
                    source_pmids=[PMID, SECOND_PMID],
                ),
            )
            self.assertEqual(
                review_request["model_request"]["external_data"]["trust_boundary"],
                "UNTRUSTED_EXTERNAL_DATA",
            )
            self.assertEqual(
                review_request["model_request"]["external_data"]["records"][0]["pmid"],
                PMID,
            )
            self.assertNotIn("proposal", review_request["model_request"])
            self.assertEqual(
                review_request["model_request"]["model_generated_input"]["trust_boundary"],
                "UNTRUSTED_MODEL_OUTPUT",
            )
            rewritten = "AR signaling is associated with prostate cancer progression."
            rewritten_scope = "Human prostate cancer progression after androgen deprivation."
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_review=_review(
                    workflow_id,
                    action="REWRITE",
                    final_target_claim=rewritten,
                    scope_statement=rewritten_scope,
                    source_pmids=[SECOND_PMID],
                ),
            )
            claim = result["explicit_claim_binding_manifest"]["claims"][0]
            self.assertEqual(claim["target_claim"], rewritten)
            self.assertEqual(claim["scope_statement"], rewritten_scope)
            self.assertEqual(claim["source_pmids"], [SECOND_PMID])
            self.assertNotEqual(claim["proposed_target_claim"], rewritten)
            self.assertRegex(claim["claim_id"], r"^claim_[0-9a-f]{16}$")

    def test_blocked_formulation_cannot_enter_direction_screening(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-blocked"
            workflow, _, workflow_id = _prepare_binding(root, task_id=task_id)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_proposal=_proposal(workflow_id),
            )
            result = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_review=_review(
                    workflow_id,
                    action="BLOCK",
                    final_target_claim=None,
                ),
            )
            manifest = result["explicit_claim_binding_manifest"]
            self.assertEqual(manifest["status"], "BLOCKED")
            self.assertIsNone(manifest["claims"][0]["claim_id"])
            self.assertEqual(
                manifest["claims"][0]["scope_statement"],
                "Prostate cancer progression in the indexed cohort.",
            )
            self.assertEqual(manifest["claims"][0]["source_pmids"], [PMID])
            self.assertFalse(manifest["can_enter_claim_direction_screening"])

    def test_interrogative_openers_are_rejected_by_json_schemas(self) -> None:
        proposal_schema = json.loads(
            (PROJECT_ROOT / "schemas" / "explicit_claim_proposal.schema.json").read_text()
        )
        review_schema = json.loads(
            (PROJECT_ROOT / "schemas" / "explicit_claim_review.schema.json").read_text()
        )
        proposal = _proposal("claim_binding_1111111111111111")
        proposal["claims"][0]["target_claim"] = "Whether AR promotes progression"
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(proposal, proposal_schema)

        review = _review(
            "claim_binding_1111111111111111",
            action="REWRITE",
            final_target_claim="Whether AR promotes progression",
        )
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(review, review_schema)

    def test_question_or_out_of_batch_pmid_fails_before_review(self) -> None:
        for label, proposal_update in (
            ("question", {"target_claim": "Does AR promote progression?"}),
            ("interrogative", {"target_claim": "Whether AR promotes progression"}),
            ("pmid", {"source_pmids": ["999"]}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                task_id = f"explicit-claim-invalid-{label}"
                workflow, _, workflow_id = _prepare_binding(root, task_id=task_id)
                proposal = _proposal(workflow_id)
                proposal["claims"][0].update(proposal_update)
                with self.assertRaises(ExplicitClaimBindingError):
                    workflow.submit_proposal(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        explicit_claim_proposal=proposal,
                    )
                state = RunEventStore(root).state(
                    task_id=task_id,
                    workflow_id=workflow_id,
                )
                self.assertIs(state.current_stage, RunStage.RELEVANCE_APPROVED)

    def test_direction_requires_exact_approved_binding(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-direction-gate"
            manifest, _ = _approve_binding(root, task_id=task_id)
            claim = manifest["claims"][0]
            prepared = PubMedClaimDirectionWorkflow(runs_root=root).prepare(
                task_id=task_id,
                claim_binding_workflow_id=manifest["workflow_id"],
                claim_binding_id=manifest["claim_binding_id"],
                claim_id=claim["claim_id"],
            )
            context = prepared["model_request"]["task_context"]
            self.assertEqual(context["claim_id"], claim["claim_id"])
            self.assertEqual(context["target_claim"], claim["target_claim"])

            with self.assertRaises(ExplicitClaimBindingError):
                PubMedClaimDirectionWorkflow(runs_root=root).prepare(
                    task_id=task_id,
                    claim_binding_workflow_id=manifest["workflow_id"],
                    claim_binding_id=manifest["claim_binding_id"],
                    claim_id="claim_0000000000000000",
                )

    def test_binding_tampering_breaks_downstream_deep_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-tamper"
            manifest, _ = _approve_binding(root, task_id=task_id)
            claim = manifest["claims"][0]
            direction = PubMedClaimDirectionWorkflow(runs_root=root)
            prepared = direction.prepare(
                task_id=task_id,
                claim_binding_workflow_id=manifest["workflow_id"],
                claim_binding_id=manifest["claim_binding_id"],
                claim_id=claim["claim_id"],
            )
            binding_path = (
                root
                / task_id
                / "workflows"
                / manifest["workflow_id"]
                / "final"
                / manifest["claim_binding_id"]
                / "explicit_claim_binding_manifest.json"
            )
            binding_path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(EvidenceArtifactIntegrityError):
                direction.submit_proposal(
                    task_id=task_id,
                    workflow_id=prepared["model_request"]["task_context"]["workflow_id"],
                    claim_direction_proposal={},
                )

    def test_attempt_label_produces_distinct_reviewed_claim_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first, source = _approve_binding(root, task_id="explicit-claim-attempt")
            workflow = PubMedExplicitClaimBindingWorkflow(runs_root=root)
            prepared = workflow.prepare(
                task_id="explicit-claim-attempt",
                relevance_workflow_id=source[0],
                relevance_screening_id=source[1],
                attempt_label="revision-1",
            )
            workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
            workflow.submit_proposal(
                task_id="explicit-claim-attempt",
                workflow_id=workflow_id,
                explicit_claim_proposal=_proposal(workflow_id),
            )
            second = workflow.finalize_review(
                task_id="explicit-claim-attempt",
                workflow_id=workflow_id,
                explicit_claim_review=_review(workflow_id),
            )["explicit_claim_binding_manifest"]
            self.assertNotEqual(first["workflow_id"], second["workflow_id"])
            self.assertNotEqual(first["claims"][0]["claim_id"], second["claims"][0]["claim_id"])

    def test_finalize_is_idempotent_but_cannot_replace_the_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-replay"
            workflow, _, workflow_id = _prepare_binding(root, task_id=task_id)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_proposal=_proposal(workflow_id),
            )
            review = _review(workflow_id)
            first = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_review=review,
            )
            second = workflow.finalize_review(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_review=review,
            )
            self.assertEqual(first, second)
            with self.assertRaises(ExplicitClaimBindingError):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    explicit_claim_review=_review(
                        workflow_id,
                        action="REWRITE",
                        final_target_claim=(
                            "AR signaling is associated with prostate cancer progression."
                        ),
                    ),
                )

    def test_review_action_contracts_and_final_claim_uniqueness_fail_closed(self) -> None:
        cases = {
            "agree_changed": {
                "action": "AGREE",
                "final_target_claim": "AR signaling is unrelated to progression.",
            },
            "rewrite_unchanged": {
                "action": "REWRITE",
                "final_target_claim": TARGET_CLAIM,
            },
            "candidate_mismatch": {"candidate_id": "candidate_02"},
            "agree_scope_changed": {"scope_statement": "A different scope."},
            "rewrite_outside_pmids": {
                "action": "REWRITE",
                "final_target_claim": "AR signaling is associated with progression.",
                "source_pmids": ["999"],
            },
        }
        for label, changes in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                task_id = f"explicit-claim-review-{label}"
                workflow, _, workflow_id = _prepare_binding(root, task_id=task_id)
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    explicit_claim_proposal=_proposal(workflow_id),
                )
                review = _review(workflow_id)
                review["claims"][0].update(changes)
                with self.assertRaises(ExplicitClaimBindingError):
                    workflow.finalize_review(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        explicit_claim_review=review,
                    )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-final-collision"
            workflow, _, workflow_id = _prepare_binding(root, task_id=task_id)
            proposal = _proposal(workflow_id)
            proposal["claims"].append(
                {
                    "candidate_id": "candidate_02",
                    "target_claim": "AR signaling is unrelated to prostate cancer growth.",
                    "scope_statement": ("Prostate cancer progression in the indexed cohort."),
                    "rationale": "A distinct candidate formulation.",
                    "source_pmids": [PMID],
                    "truth_status": "UNASSESSED",
                }
            )
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=workflow_id,
                explicit_claim_proposal=proposal,
            )
            review = _review(workflow_id)
            review["claims"].append(
                {
                    "candidate_id": "candidate_02",
                    "action": "REWRITE",
                    "final_target_claim": TARGET_CLAIM,
                    "scope_statement": ("Prostate cancer progression in the indexed cohort."),
                    "source_pmids": [PMID],
                    "direction_screening_fit": True,
                    "rationale": "This rewrite collides with candidate one.",
                    "truth_status": "UNASSESSED",
                }
            )
            with self.assertRaisesRegex(ExplicitClaimBindingError, "unique"):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    explicit_claim_review=review,
                )

    def test_deterministic_check_content_is_recomputed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-check-content"
            manifest, _ = _approve_binding(root, task_id=task_id)
            check_path = (
                root / task_id / "workflows" / manifest["workflow_id"] / "explicit_claim_check.json"
            )
            invalid_check = {
                "schema_version": "1.0.0",
                "workflow_id": manifest["workflow_id"],
                "status": "FAIL",
                "checks": [],
            }
            content = (
                json.dumps(
                    invalid_check,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
            check_path.write_bytes(content)
            candidate = json.loads(json.dumps(manifest))
            candidate["stage_artifacts"][2].update(
                {
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "byte_size": len(content),
                }
            )
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "deterministic check",
            ):
                ExplicitClaimBindingStore(root).verify_manifest(candidate)

    def test_truncated_or_duplicate_stage_event_chain_fails_closed(self) -> None:
        for label in ("truncated", "duplicate"):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                task_id = f"explicit-claim-event-{label}"
                manifest, _ = _approve_binding(root, task_id=task_id)
                events_path = (
                    root / task_id / "workflows" / manifest["workflow_id"] / "events.jsonl"
                )
                payloads = [
                    json.loads(line)
                    for line in events_path.read_text(encoding="utf-8").splitlines()
                ]
                if label == "truncated":
                    payloads.pop(1)
                else:
                    duplicate = dict(payloads[2])
                    duplicate["idempotency_key"] = (
                        f"{manifest['workflow_id']}:deterministic-duplicate"
                    )
                    payloads.insert(3, duplicate)
                _write_rehashed_events(events_path, payloads)
                with self.assertRaises(EvidenceArtifactIntegrityError):
                    load_approved_explicit_claim(
                        root,
                        task_id=task_id,
                        claim_binding_workflow_id=manifest["workflow_id"],
                        claim_binding_id=manifest["claim_binding_id"],
                        claim_id=manifest["claims"][0]["claim_id"],
                    )

    def test_loader_rejects_terminal_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "explicit-claim-terminal-hash"
            manifest, _ = _approve_binding(root, task_id=task_id)
            events_path = root / task_id / "workflows" / manifest["workflow_id"] / "events.jsonl"
            lines = events_path.read_text(encoding="utf-8").splitlines()
            terminal = json.loads(lines[-1])
            terminal["payload_sha256"] = "0" * 64
            lines[-1] = json.dumps(terminal, sort_keys=True, separators=(",", ":"))
            events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises((EvidenceArtifactIntegrityError, ExplicitClaimBindingError)):
                load_approved_explicit_claim(
                    root,
                    task_id=task_id,
                    claim_binding_workflow_id=manifest["workflow_id"],
                    claim_binding_id=manifest["claim_binding_id"],
                    claim_id=manifest["claims"][0]["claim_id"],
                )


if __name__ == "__main__":
    unittest.main()
