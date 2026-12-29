from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.certainty_contracts import (
    EvidenceCertaintyContractError,
    EvidenceCertaintyContractRegistry,
    validate_certainty_contract_snapshot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceCertaintyContractTests(unittest.TestCase):
    def test_contract_fixes_grade_domains_and_conservative_policy(
        self,
    ) -> None:
        registry = EvidenceCertaintyContractRegistry()
        contract = registry.contract(
            "pca.evidence.synthesis_execution",
            "0.1.0",
        )
        self.assertEqual(
            contract.payload["downgrade_domains"],
            [
                "RISK_OF_BIAS",
                "INCONSISTENCY",
                "INDIRECTNESS",
                "IMPRECISION",
                "PUBLICATION_BIAS",
            ],
        )
        self.assertEqual(
            contract.payload["upgrade_factors"],
            [
                "LARGE_EFFECT",
                "DOSE_RESPONSE",
                "OPPOSING_PLAUSIBLE_CONFOUNDING",
            ],
        )
        method = contract.payload["supported_appraisal_methods"][0]
        self.assertEqual(method["starting_certainty"], "LOW")
        self.assertFalse(
            contract.payload["project_safety_policy"][
                "automatic_domain_judgement_allowed"
            ]
        )

    def test_snapshot_and_contract_drift_fail_closed(self) -> None:
        registry = EvidenceCertaintyContractRegistry()
        contract = registry.contract(
            "pca.evidence.synthesis_execution",
            "0.1.0",
        )
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_certainty_contract_snapshot(snapshot),
            contract.payload,
        )
        tampered = deepcopy(snapshot)
        tampered["snapshot_sha256"] = "0" * 64
        with self.assertRaises(EvidenceCertaintyContractError):
            validate_certainty_contract_snapshot(tampered)

        payload = json.loads(
            (
                PROJECT_ROOT
                / "registry"
                / "evidence_certainty"
                / "grade_v1.json"
            ).read_text(encoding="utf-8")
        )
        payload["project_safety_policy"][
            "automatic_domain_judgement_allowed"
        ] = True
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            (path / "grade_v1.json").write_text(
                json.dumps(payload),
                encoding="utf-8",
            )
            with self.assertRaises(EvidenceCertaintyContractError):
                EvidenceCertaintyContractRegistry(path).contract(
                    "pca.evidence.synthesis_execution",
                    "0.1.0",
                )


if __name__ == "__main__":
    unittest.main()
