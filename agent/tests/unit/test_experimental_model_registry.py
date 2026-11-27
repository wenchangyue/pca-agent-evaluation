from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_REGISTRY = PROJECT_ROOT / "registry" / "experimental_models"
PLAYBOOK_REGISTRY = PROJECT_ROOT / "registry" / "research_playbooks"


class ExperimentalModelRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(
            (PROJECT_ROOT / "schemas" / "experimental_model_resource.schema.json").read_text(
                encoding="utf-8"
            )
        )
        Draft202012Validator.check_schema(cls.schema)
        cls.validator = Draft202012Validator(
            cls.schema,
            format_checker=FormatChecker(),
        )
        cls.entries = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(MODEL_REGISTRY.glob("*.json"))
        ]

    def test_four_official_discovery_catalogs_validate(self) -> None:
        self.assertEqual(len(self.entries), 4)
        for entry in self.entries:
            with self.subTest(resource_id=entry["resource_id"]):
                self.validator.validate(entry)
                self.assertEqual(entry["registry_role"], "DISCOVERY_CATALOG")
                self.assertIs(entry["analysis_ready"], False)
                self.assertEqual(entry["verification_status"], "OFFICIAL_SOURCE_VERIFIED")
                self.assertTrue(
                    all(url.startswith("https://") for url in entry["verification_sources"])
                )

    def test_schema_rejects_analysis_ready_catalog(self) -> None:
        invalid = deepcopy(self.entries[0])
        invalid["analysis_ready"] = True
        with self.assertRaises(ValidationError):
            self.validator.validate(invalid)

    def test_schema_rejects_unknown_field_missing_source_and_invalid_model_type(self) -> None:
        mutations = []
        unknown = deepcopy(self.entries[0])
        unknown["downloaded_data"] = True
        mutations.append(unknown)
        missing_source = deepcopy(self.entries[0])
        missing_source["verification_sources"] = []
        mutations.append(missing_source)
        invalid_model = deepcopy(self.entries[0])
        invalid_model["model_types"] = ["patient_cohort"]
        mutations.append(invalid_model)
        for payload in mutations:
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                self.validator.validate(payload)

    def test_registry_contains_metadata_only(self) -> None:
        self.assertEqual(
            {path.suffix for path in MODEL_REGISTRY.iterdir() if path.is_file()},
            {".json", ".md"},
        )

    def test_generated_model_playbook_nodes_cannot_be_executable(self) -> None:
        catalog = json.loads(
            (PROJECT_ROOT / "registry" / "capabilities" / "classes.json").read_text(
                encoding="utf-8"
            )
        )
        statuses = {item["class_id"]: item["implementation_status"] for item in catalog["classes"]}
        request = DispatchRequest(raw_text="研究 PTEN 缺失促进前列腺癌进展的机制。")
        graph = ScientificDecomposer(registry_path=PLAYBOOK_REGISTRY).decompose(
            request,
            Dispatcher().dispatch(request),
        )
        model_nodes = tuple(
            node
            for node in graph.nodes
            if node.source_playbook.playbook_id == "pca.experimental_model_or_cross_species"
        )
        referenced = {
            class_id for node in model_nodes for class_id in node.candidate_capability_classes
        }
        self.assertEqual(len(model_nodes), 5)
        self.assertTrue(referenced)
        self.assertTrue(referenced <= set(statuses))
        self.assertEqual(
            {statuses[class_id] for class_id in referenced},
            {"NO_REGISTERED_IMPLEMENTATION"},
        )
        capability_registry = CapabilityRegistry()
        self.assertTrue(
            all(capability_registry.find_by_class(class_id) == () for class_id in referenced)
        )


if __name__ == "__main__":
    unittest.main()
