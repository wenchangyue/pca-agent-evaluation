from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.body_evidence_contracts import (
    BodyEvidenceContractError,
    BodyEvidenceContractRegistry,
    validate_contract_snapshot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BodyEvidenceContractRegistryTests(unittest.TestCase):
    def test_official_contract_has_fixed_metadata_only_structure(self) -> None:
        registry = BodyEvidenceContractRegistry()
        contract = registry.contract(
            "pca.evidence.robins_e_domain_adjudication",
            "0.1.0",
        )

        self.assertEqual(
            contract.payload["required_synthesis_target_fields"],
            [
                "target_population",
                "exposure",
                "comparator",
                "outcome",
                "time_horizon",
                "effect_interpretation_threshold",
            ],
        )
        self.assertEqual(
            contract.payload["applicability_dimensions"],
            [
                "POPULATION",
                "EXPOSURE",
                "COMPARATOR",
                "OUTCOME",
                "TIME_HORIZON",
                "EFFECT_MEASURE",
            ],
        )
        self.assertEqual(len(contract.payload["review_dimensions"]), 8)
        self.assertIn(
            "does not execute meta-analysis",
            contract.payload["method_boundary"],
        )

    def test_snapshot_and_contract_drift_fail_closed(self) -> None:
        registry = BodyEvidenceContractRegistry()
        contract = registry.contract(
            "pca.evidence.robins_e_domain_adjudication",
            "0.1.0",
        )
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_contract_snapshot(snapshot),
            contract.payload,
        )
        tampered = deepcopy(snapshot)
        tampered["snapshot_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            BodyEvidenceContractError,
            "snapshot SHA-256",
        ):
            validate_contract_snapshot(tampered)

        source = json.loads(
            (
                PROJECT_ROOT
                / "registry"
                / "body_evidence"
                / "assembly_v1.json"
            ).read_text(encoding="utf-8")
        )
        source["applicability_dimensions"][0] = "WRONG"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "contract.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaises(BodyEvidenceContractError):
                BodyEvidenceContractRegistry(Path(temp_dir))


if __name__ == "__main__":
    unittest.main()
