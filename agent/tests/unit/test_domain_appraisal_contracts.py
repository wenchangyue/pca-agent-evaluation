from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.evidence.domain_appraisal import (
    DomainAppraisalError,
    _contracts_from_snapshot,
)
from pca_research_agent.evidence.domain_appraisal_contracts import (
    DomainAppraisalContractError,
    DomainAppraisalContractRegistry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATERIAL_SHA256 = "852bb266aaeb78c76504d0f8607d898c9d617aed5a47265d870607513a9985ec"


def _source_contract() -> dict[str, object]:
    return json.loads(
        (PROJECT_ROOT / "registry" / "domain_appraisal" / "robins_e_2024.json").read_text(
            encoding="utf-8"
        )
    )


class DomainAppraisalContractRegistryTests(unittest.TestCase):
    def test_verified_contract_has_seven_ordered_domains(self) -> None:
        registry = DomainAppraisalContractRegistry()
        contract = registry.contract(
            "pca.method.robins_e_2024",
            "0.1.0",
            MATERIAL_SHA256,
        )

        self.assertEqual(
            [item["domain_id"] for item in contract.payload["domains"]],
            [f"ROBINS_E_D{number}" for number in range(1, 8)],
        )
        self.assertFalse(contract.payload["question_text_bundled"])
        self.assertFalse(contract.payload["algorithm_rules_bundled"])
        self.assertFalse(contract.payload["automated_overall_judgement_allowed"])
        snapshot = registry.snapshot_payload((contract,))
        self.assertRegex(snapshot["snapshot_sha256"], r"^[0-9a-f]{64}$")

    def test_material_drift_fails_closed(self) -> None:
        with self.assertRaisesRegex(
            DomainAppraisalContractError,
            "material SHA-256",
        ):
            DomainAppraisalContractRegistry().contract(
                "pca.method.robins_e_2024",
                "0.1.0",
                "0" * 64,
            )

    def test_reordered_domains_are_rejected(self) -> None:
        source = _source_contract()
        source["domains"][0], source["domains"][1] = (
            source["domains"][1],
            source["domains"][0],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            (directory / "contract.json").write_text(
                json.dumps(source),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                DomainAppraisalContractError,
                "D1-D7",
            ):
                DomainAppraisalContractRegistry(directory)

    def test_duplicate_method_contracts_are_rejected(self) -> None:
        source = _source_contract()
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            for filename in ("first.json", "second.json"):
                (directory / filename).write_text(
                    json.dumps(source),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(
                DomainAppraisalContractError,
                "Duplicate domain-appraisal contract",
            ):
                DomainAppraisalContractRegistry(directory)

    def test_question_id_must_match_domain_prefix(self) -> None:
        source = _source_contract()
        source["domains"][1]["variants"][0]["signalling_question_ids"][0] = "1.1"
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            (directory / "contract.json").write_text(
                json.dumps(source),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                DomainAppraisalContractError,
                "Question identity differs",
            ):
                DomainAppraisalContractRegistry(directory)

    def test_snapshot_rejects_duplicate_methods_and_hash_tampering(self) -> None:
        registry = DomainAppraisalContractRegistry()
        contract = registry.contract(
            "pca.method.robins_e_2024",
            "0.1.0",
            MATERIAL_SHA256,
        )
        with self.assertRaisesRegex(
            DomainAppraisalContractError,
            "duplicate methods",
        ):
            registry.snapshot_payload((contract, contract))

        snapshot = registry.snapshot_payload((contract,))
        snapshot["snapshot_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            DomainAppraisalError,
            "snapshot SHA-256",
        ):
            _contracts_from_snapshot(snapshot)
