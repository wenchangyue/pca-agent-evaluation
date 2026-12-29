from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DispatchCliTests(unittest.TestCase):
    def test_cli_emits_dispatch_json(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pca_research_agent",
                "dispatch",
                "神经内分泌前列腺癌有什么特征？",
                "--compact",
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "ROUTED")
        self.assertEqual(payload["route"], "SCIENTIFIC_DECOMPOSITION")
        self.assertEqual(payload["next_stage"], "SCIENTIFIC_DECOMPOSER")


if __name__ == "__main__":
    unittest.main()
