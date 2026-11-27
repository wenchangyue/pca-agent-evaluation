from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.synthesis_contracts import (
    EvidenceSynthesisContractError,
    EvidenceSynthesisContractRegistry,
    validate_contract_snapshot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class EvidenceSynthesisContractTests(unittest.TestCase):
    def test_contract_fixes_paired_models_and_method_boundaries(
        self,
    ) -> None:
        registry = EvidenceSynthesisContractRegistry()
        contract = registry.contract(
            "pca.evidence.body_of_evidence_assembly",
            "0.1.0",
        )
        meta = contract.payload["meta_analysis"]
        self.assertEqual(
            meta["reported_models"],
            [
                "COMMON_EFFECT_INVERSE_VARIANCE",
                "RANDOM_EFFECTS_REML_KNHA",
            ],
        )
        self.assertFalse(meta["primary_model_automatically_selected"])
        self.assertFalse(meta["model_choice_based_on_heterogeneity_test"])
        self.assertFalse(
            contract.payload["structured_tabulation"][
                "significance_vote_counting_allowed"
            ]
        )
        self.assertEqual(len(contract.payload["review_dimensions"]), 10)

    def test_snapshot_and_contract_drift_fail_closed(self) -> None:
        registry = EvidenceSynthesisContractRegistry()
        contract = registry.contract(
            "pca.evidence.body_of_evidence_assembly",
            "0.1.0",
        )
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_contract_snapshot(snapshot),
            contract.payload,
        )
        tampered = deepcopy(snapshot)
        tampered["snapshot_sha256"] = "0" * 64
        with self.assertRaises(EvidenceSynthesisContractError):
            validate_contract_snapshot(tampered)

        payload = json.loads(
            (
                PROJECT_ROOT
                / "registry"
                / "evidence_synthesis"
                / "execution_v1.json"
            ).read_text(encoding="utf-8")
        )
        payload["meta_analysis"][
            "primary_model_automatically_selected"
        ] = True
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            (path / "execution_v1.json").write_text(
                json.dumps(payload),
                encoding="utf-8",
            )
            with self.assertRaises(EvidenceSynthesisContractError):
                EvidenceSynthesisContractRegistry(path).contract(
                    "pca.evidence.body_of_evidence_assembly",
                    "0.1.0",
                )


if __name__ == "__main__":
    unittest.main()
