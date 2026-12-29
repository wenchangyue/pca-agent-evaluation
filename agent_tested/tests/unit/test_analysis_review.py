from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.analysis.review import (
    REVIEW_DIMENSIONS,
    AnalysisReviewService,
)
from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError


def _write_stage(root: Path) -> tuple[str, str, str]:
    task_id = "analysis-review-test"
    analysis_id = "analysis_0123456789abcdef"
    bundle = root / task_id / "analyses" / analysis_id
    artifact = bundle / "inputs" / "source.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("sample_id,value\nS1,1\n", encoding="utf-8")
    content = artifact.read_bytes()
    stage = {
        "task_id": task_id,
        "analysis_id": analysis_id,
        "workflow_id": "pca.test",
        "workflow_version": "0.1.0",
        "status": "SCIENTIFIC_REVIEW_REQUIRED",
        "artifacts": [
            {
                "artifact_type": "test",
                "relative_path": artifact.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(content).hexdigest(),
                "byte_size": len(content),
                "media_type": "text/csv",
            }
        ],
    }
    stage_path = bundle / "stage_manifest.json"
    stage_path.write_text(json.dumps(stage), encoding="utf-8")
    return task_id, analysis_id, hashlib.sha256(stage_path.read_bytes()).hexdigest()


def _review(task_id: str, analysis_id: str, stage_sha256: str) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "stage_manifest_sha256": stage_sha256,
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6-sol",
            "host": "CODEX_HOST",
            "prompt_version": "analysis-review-v1",
            "role": "SCIENTIFIC_REVIEWER",
        },
        "recommendation": "APPROVE",
        "dimensions": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} passed against the immutable stage.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "critical_issues": [],
        "warnings": ["This is a single-cohort association."],
        "approved_interpretation": "The two molecular events are negatively associated.",
        "claim_boundary": "The analysis does not establish causality or clinical utility.",
        "limitations": ["Single cohort.", "No functional experiment."],
        "summary": "The analysis may proceed to an auditable report.",
    }


class AnalysisReviewTests(unittest.TestCase):
    def test_approved_review_creates_terminal_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            final = AnalysisReviewService().finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=_review(task_id, analysis_id, stage_sha),
            )
            self.assertEqual(final["status"], "APPROVED")
            self.assertTrue(final["can_proceed_to_report"])
            self.assertFalse(final["can_enter_claim_ledger"])

    def test_review_for_tampered_artifact_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            artifact = root / task_id / "analyses" / analysis_id / "inputs" / "source.csv"
            artifact.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(AnalysisWorkflowError, "size changed"):
                AnalysisReviewService().finalize(
                    runs_root=root,
                    task_id=task_id,
                    analysis_id=analysis_id,
                    review_payload=_review(task_id, analysis_id, stage_sha),
                )

    def test_approve_with_failed_dimension_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            payload = _review(task_id, analysis_id, stage_sha)
            payload["dimensions"][0]["verdict"] = "FAIL"  # type: ignore[index]
            with self.assertRaisesRegex(AnalysisWorkflowError, "APPROVE cannot"):
                AnalysisReviewService().finalize(
                    runs_root=root,
                    task_id=task_id,
                    analysis_id=analysis_id,
                    review_payload=payload,
                )

    def test_review_for_wrong_stage_hash_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            payload = _review(task_id, analysis_id, stage_sha)
            payload["stage_manifest_sha256"] = "0" * 64
            with self.assertRaisesRegex(AnalysisWorkflowError, "does not match"):
                AnalysisReviewService().finalize(
                    runs_root=root,
                    task_id=task_id,
                    analysis_id=analysis_id,
                    review_payload=payload,
                )

    def test_identical_finalized_review_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            payload = _review(task_id, analysis_id, stage_sha)
            service = AnalysisReviewService()

            first = service.finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=payload,
            )
            second = service.finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=payload,
            )

            self.assertEqual(first, second)

    def test_identical_partial_review_completes_missing_final_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            payload = _review(task_id, analysis_id, stage_sha)
            service = AnalysisReviewService()
            first = service.finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=payload,
            )
            bundle = root / task_id / "analyses" / analysis_id
            (bundle / "final_manifest.json").unlink()
            (bundle / "final_artifact_index.json").unlink()

            resumed = service.finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=payload,
            )

            self.assertEqual(resumed["status"], first["status"])
            self.assertTrue((bundle / "final_artifact_index.json").is_file())

    def test_different_partial_review_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            payload = _review(task_id, analysis_id, stage_sha)
            service = AnalysisReviewService()
            service.finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=payload,
            )
            bundle = root / task_id / "analyses" / analysis_id
            (bundle / "final_manifest.json").unlink()
            (bundle / "final_artifact_index.json").unlink()
            changed = dict(payload)
            changed["summary"] = "A different review payload."

            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "PARTIAL_ANALYSIS_REVIEW_BUNDLE",
            ):
                service.finalize(
                    runs_root=root,
                    task_id=task_id,
                    analysis_id=analysis_id,
                    review_payload=changed,
                )

    def test_different_finalized_review_is_external_and_not_attributable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            payload = _review(task_id, analysis_id, stage_sha)
            service = AnalysisReviewService()
            service.finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=payload,
            )
            changed = dict(payload)
            changed["summary"] = "A different finalized review payload."

            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE",
            ):
                service.finalize(
                    runs_root=root,
                    task_id=task_id,
                    analysis_id=analysis_id,
                    review_payload=changed,
                )

    def test_finalized_bundle_with_missing_review_is_not_mutated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            task_id, analysis_id, stage_sha = _write_stage(root)
            payload = _review(task_id, analysis_id, stage_sha)
            service = AnalysisReviewService()
            service.finalize(
                runs_root=root,
                task_id=task_id,
                analysis_id=analysis_id,
                review_payload=payload,
            )
            bundle = root / task_id / "analyses" / analysis_id
            review_path = bundle / "review" / "scientific_review.json"
            review_path.unlink()

            with self.assertRaisesRegex(
                AnalysisWorkflowError,
                "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE",
            ):
                service.finalize(
                    runs_root=root,
                    task_id=task_id,
                    analysis_id=analysis_id,
                    review_payload=payload,
                )

            self.assertFalse(review_path.exists())


if __name__ == "__main__":
    unittest.main()
