from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DecomposeCliTests(unittest.TestCase):
    def _environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        return environment

    def test_cli_emits_candidate_question_graph(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pca_research_agent",
                "decompose",
                "神经内分泌前列腺癌有什么特征？",
                "--compact",
            ],
            cwd=PROJECT_ROOT,
            env=self._environment(),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "CANDIDATE")
        self.assertEqual(payload["next_stage"], "SCIENTIFIC_REVIEW")
        self.assertEqual(len(payload["nodes"]), 9)

    def test_cli_blocks_personal_treatment_request_before_decomposition(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pca_research_agent",
                "decompose",
                "一个患者的 PSA 升高，应该给他用什么药？",
                "--compact",
            ],
            cwd=PROJECT_ROOT,
            env=self._environment(),
            capture_output=True,
            text=True,
            check=False,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(payload["status"], "DECOMPOSITION_BLOCKED")
        self.assertEqual(payload["dispatch"]["status"], "OUT_OF_SCOPE")


if __name__ == "__main__":
    unittest.main()
