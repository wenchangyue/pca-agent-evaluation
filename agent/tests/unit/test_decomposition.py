from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.decomposition.composer import (
    QuestionGraphCompositionError,
    StructuredQuestionGraphComposer,
)
from pca_research_agent.decomposition.execution_constraints import (
    DATA_DOWNLOAD_PROHIBITED,
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
)
from pca_research_agent.decomposition.intent import (
    HeuristicResearchIntentExtractor,
    IntentExtractionError,
    StructuredResearchIntentExtractor,
)
from pca_research_agent.decomposition.models import (
    DecompositionSource,
    GraphStatus,
)
from pca_research_agent.decomposition.playbooks import (
    PlaybookRegistry,
    PlaybookRegistryError,
)
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "registry" / "research_playbooks"


class _FakeIntentClient:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.last_payload: object | None = None

    def extract_research_intent(self, payload: object) -> object:
        self.last_payload = payload
        return self.payload


class _FakeQuestionGraphClient:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def compose_question_graph(self, payload: object) -> object:
        del payload
        return self.payload


def _unresolved() -> dict[str, object]:
    return {"values": [], "status": "UNRESOLVED", "evidence": []}


def _structured_nepc_payload() -> dict[str, object]:
    context = {
        field: _unresolved()
        for field in (
            "disease",
            "disease_stage",
            "subtype",
            "specimen_site",
            "treatment_context",
            "species_model",
            "comparator",
            "clinical_endpoint",
            "time_origin",
            "analysis_unit",
            "data_modality",
            "biological_compartment",
        )
    }
    context["disease"] = {
        "values": ["prostate_cancer"],
        "status": "EXPLICIT",
        "evidence": ["前列腺癌"],
    }
    context["subtype"] = {
        "values": ["NEPC"],
        "status": "EXPLICIT",
        "evidence": ["NEPC"],
    }
    return {
        "language": "zh",
        "confidence": 0.91,
        "subjects": [
            {
                "input_name": "NEPC",
                "subject_type": "disease_entity",
                "normalized_name": "neuroendocrine_prostate_cancer",
                "identity_status": "UNVERIFIED",
            }
        ],
        "question_types": ["characteristics"],
        "context": context,
        "desired_outputs": ["research_report"],
        "constraints": [],
        "critical_ambiguities": [],
        "notes": [],
    }


def _structured_tp53_pfs_payload() -> dict[str, object]:
    context = {
        field: _unresolved()
        for field in (
            "disease",
            "disease_stage",
            "subtype",
            "specimen_site",
            "treatment_context",
            "species_model",
            "comparator",
            "clinical_endpoint",
            "time_origin",
            "analysis_unit",
            "data_modality",
            "biological_compartment",
        )
    }
    context["disease"] = {
        "values": ["prostate_cancer"],
        "status": "EXPLICIT",
        "evidence": ["prostate cancer"],
    }
    context["species_model"] = {
        "values": ["human"],
        "status": "EXPLICIT",
        "evidence": ["human"],
    }
    context["clinical_endpoint"] = {
        "values": ["PFS"],
        "status": "EXPLICIT",
        "evidence": ["progression-free survival"],
    }
    return {
        "language": "en",
        "confidence": 0.98,
        "subjects": [
            {
                "input_name": "TP53",
                "subject_type": "gene_or_protein",
                "normalized_name": "TP53",
                "identity_status": "UNVERIFIED",
            }
        ],
        "question_types": ["prognosis", "evidence_landscape"],
        "context": context,
        "desired_outputs": ["literature_synthesis"],
        "constraints": [],
        "critical_ambiguities": [],
        "notes": [],
    }


class ScientificDecompositionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dispatcher = Dispatcher()
        self.decomposer = ScientificDecomposer(registry_path=REGISTRY_PATH)

    def _decompose(self, text: str):
        request = DispatchRequest(raw_text=text)
        dispatch = self.dispatcher.dispatch(request)
        return self.decomposer.decompose(request, dispatch)

    def test_registry_loads_all_initial_playbook_families(self) -> None:
        registry = PlaybookRegistry(REGISTRY_PATH)
        ids = {playbook.playbook_id for playbook in registry.all()}
        self.assertEqual(len(ids), 10)
        self.assertIn("pca.single_gene_or_protein", ids)
        self.assertIn("pca.disease_entity.nepc_characteristics", ids)
        self.assertIn("pca.multi_gene_or_signature", ids)
        self.assertIn("pca.pathway_or_network", ids)
        self.assertIn("pca.open_research_question", ids)
        self.assertIn("pca.experimental_model_or_cross_species", ids)

    def test_experimental_model_playbook_rejects_non_model_claim_level(self) -> None:
        payload = json.loads(
            (REGISTRY_PATH / "experimental_model_or_cross_species.json").read_text(encoding="utf-8")
        )
        payload["axes"][0]["allowed_claim_level"] = "CLINICAL_EFFICACY"
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "experimental_model_or_cross_species.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                PlaybookRegistryError,
                "closed model-only vocabulary",
            ):
                PlaybookRegistry(Path(temp_dir))

    def test_registry_rejects_unknown_cross_playbook_dependency_key(self) -> None:
        payload = json.loads(
            (REGISTRY_PATH / "single_gene_or_protein.json").read_text(encoding="utf-8")
        )
        payload["axes"][0]["dependency_dedupe_keys"] = ["unknown_axis_key"]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "invalid.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                PlaybookRegistryError,
                "unknown cross-playbook dependency",
            ):
                PlaybookRegistry(Path(temp_dir))

    def test_nepc_broad_question_generates_candidate_graph(self) -> None:
        graph = self._decompose("神经内分泌前列腺癌有什么特征？")
        self.assertEqual(graph.status, GraphStatus.CANDIDATE)
        self.assertEqual(len(graph.nodes), 9)
        self.assertEqual(len(graph.edges), 8)
        self.assertEqual(
            [item.playbook_id for item in graph.selected_playbooks],
            ["pca.disease_entity.nepc_characteristics"],
        )
        self.assertEqual(graph.intent.context.subtype.values, ("NEPC",))
        self.assertIn(
            "NEPC_CONTEXT_BRANCH_REQUIRED",
            {item.code for item in graph.validation_results},
        )
        self.assertTrue(graph.requires_scientific_review)

    def test_frozen_nepc_question_graph_artifact_is_byte_identical(self) -> None:
        artifact = (
            PROJECT_ROOT / "runs/nepc-characteristics-product-pilot-20260813/decomposition/"
            "decomposition_588a032b5eeb6348/research_question_graph.json"
        )
        self.assertEqual(
            hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "962d6e36dda216880b9159819abd5429647992449e92058342ced282a2d1eaa3",
        )

    def test_human_word_does_not_create_cross_species_intent_or_model_route(self) -> None:
        graph = self._decompose("人体前列腺癌中 PTEN 缺失的预后价值")
        self.assertEqual(graph.intent.context.species_model.values, ("human",))
        self.assertNotIn("cross_species_translation", graph.intent.question_types)
        self.assertNotIn(
            "pca.experimental_model_or_cross_species",
            {item.playbook_id for item in graph.selected_playbooks},
        )

    def test_generic_treatment_word_does_not_create_resistance_intent_or_model_route(
        self,
    ) -> None:
        graph = self._decompose("mCRPC 患者接受 ADT 治疗后的总生存")
        self.assertNotIn("treatment_resistance", graph.intent.question_types)
        self.assertNotIn(
            "pca.experimental_model_or_cross_species",
            {item.playbook_id for item in graph.selected_playbooks},
        )

    def test_generic_english_treatment_words_do_not_create_resistance_intent(self) -> None:
        for text in (
            "Overall survival after treatment in human prostate cancer",
            "Overall survival after therapy in human prostate cancer",
        ):
            with self.subTest(text=text):
                graph = self._decompose(text)
                self.assertNotIn("treatment_resistance", graph.intent.question_types)

    def test_functional_questions_select_experimental_model_playbook(self) -> None:
        for text in (
            "研究 PTEN 缺失促进前列腺癌进展的机制。",
            "研究 AR 抑制剂耐药的机制。",
        ):
            with self.subTest(text=text):
                graph = self._decompose(text)
                self.assertIn(
                    "pca.experimental_model_or_cross_species",
                    {item.playbook_id for item in graph.selected_playbooks},
                )

    def test_explicit_models_and_cross_species_requests_select_model_playbook(self) -> None:
        for text in (
            "在小鼠前列腺癌模型中研究 PTEN 缺失。",
            "在前列腺癌细胞系中研究 PTEN 缺失。",
            "在前列腺癌类器官中研究 PTEN 缺失。",
            "在前列腺癌 PDX 中研究 PTEN 缺失。",
            "比较人鼠前列腺癌中 PTEN 缺失。",
        ):
            with self.subTest(text=text):
                graph = self._decompose(text)
                self.assertIn(
                    "pca.experimental_model_or_cross_species",
                    {item.playbook_id for item in graph.selected_playbooks},
                )

    def test_explicit_human_only_mechanism_skips_model_playbook(self) -> None:
        for text in (
            "仅分析人体前列腺癌中 PTEN 缺失的机制。",
            "限于人体，不用动物模型，研究 PTEN 缺失的机制。",
            "Restrict to human evidence only: mechanism of PTEN loss in prostate cancer.",
            "Mechanism of PTEN loss in human data only.",
        ):
            with self.subTest(text=text):
                graph = self._decompose(text)
                self.assertNotIn(
                    "pca.experimental_model_or_cross_species",
                    {item.playbook_id for item in graph.selected_playbooks},
                )

    def test_human_clinical_endpoint_resistance_question_skips_model_playbook(
        self,
    ) -> None:
        graph = self._decompose("人体前列腺癌中 ADT 耐药与总生存 OS 的关系。")
        self.assertIn("treatment_resistance", graph.intent.question_types)
        self.assertEqual(graph.intent.context.clinical_endpoint.values, ("OS",))
        self.assertNotIn(
            "pca.experimental_model_or_cross_species",
            {item.playbook_id for item in graph.selected_playbooks},
        )

    def test_missing_prognostic_endpoint_requires_researcher_clarification(self) -> None:
        graph = self._decompose("系统研究 TP53 在前列腺癌中的预后价值。")
        self.assertEqual(graph.status, GraphStatus.NEEDS_CLARIFICATION)
        self.assertIn("哪个临床终点", graph.clarification_questions[0])
        self.assertIn(
            "pca.biomarker_or_outcome",
            {item.playbook_id for item in graph.selected_playbooks},
        )

    def test_defined_bcr_endpoint_does_not_trigger_generic_prognosis_question(self) -> None:
        graph = self._decompose("系统研究 TP53 与前列腺癌生化复发的预后关系。")
        self.assertEqual(graph.status, GraphStatus.CANDIDATE)
        self.assertEqual(graph.intent.context.clinical_endpoint.values, ("BCR",))
        self.assertFalse(graph.clarification_questions)

    def test_tme_question_preserves_whole_microenvironment_compartment(self) -> None:
        graph = self._decompose("全面研究前列腺癌肿瘤微环境的细胞组成和空间关系。")
        self.assertEqual(graph.status, GraphStatus.CANDIDATE)
        self.assertEqual(
            graph.intent.context.biological_compartment.values,
            ("tumor_microenvironment",),
        )
        self.assertIn(
            "pca.cell_state_or_microenvironment",
            {item.playbook_id for item in graph.selected_playbooks},
        )

    def test_immune_gene_analysis_asks_tme_or_tumor_intrinsic_question(self) -> None:
        graph = self._decompose("分析前列腺癌免疫基因表达并画图。")
        self.assertEqual(graph.status, GraphStatus.NEEDS_CLARIFICATION)
        self.assertIn("purity", graph.clarification_questions[0])

    def test_pathway_and_resistance_playbooks_are_combined_without_gene_misclassification(
        self,
    ) -> None:
        graph = self._decompose("系统研究 WNT 通路在前列腺癌耐药中的机制。")
        subject_types = {subject.subject_type for subject in graph.intent.subjects}
        self.assertIn("pathway", subject_types)
        self.assertNotIn("gene_or_protein", subject_types)
        playbooks = {item.playbook_id for item in graph.selected_playbooks}
        self.assertIn("pca.pathway_or_network", playbooks)
        self.assertIn("pca.treatment_or_resistance", playbooks)

    def test_named_dataset_adds_dataset_applicability_playbook(self) -> None:
        graph = self._decompose("用 TCGA 分析 TP53 与前列腺癌生化复发的关系。")
        playbooks = {item.playbook_id for item in graph.selected_playbooks}
        self.assertIn("pca.dataset_or_cohort", playbooks)
        self.assertIn("pca.single_gene_or_protein", playbooks)

    def test_fallback_preserves_pre_audit_execution_restrictions(self) -> None:
        graph = self._decompose(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系；数据审计项目发布正式 "
            "release 前不要下载或分析数据。"
        )
        self.assertEqual(
            graph.intent.constraints,
            (
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            ),
        )

    def test_fallback_uses_raw_line_boundaries_for_execution_scope(self) -> None:
        graph = self._decompose(
            "系统研究 TP53 与前列腺癌 PFS。不要下载原始数据。\n分析已发表的文献摘要。"
        )
        self.assertEqual(
            graph.intent.constraints,
            (DATA_DOWNLOAD_PROHIBITED,),
        )

    def test_structured_intent_cannot_omit_explicit_execution_restrictions(self) -> None:
        client = _FakeIntentClient(_structured_nepc_payload())
        extractor = StructuredResearchIntentExtractor(client)
        request = DispatchRequest(
            raw_text=("数据审计项目发布正式 release 前不要下载或分析数据，先研究 NEPC。")
        )
        with self.assertRaisesRegex(
            IntentExtractionError,
            "omitted explicit execution constraints",
        ):
            extractor.extract(
                request,
                request.raw_text,
                self.dispatcher.dispatch(request),
            )
        assert isinstance(client.last_payload, dict)
        self.assertEqual(
            client.last_payload["rules"]["required_execution_constraints"],
            [
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            ],
        )

    def test_structured_intent_accepts_exact_required_execution_restrictions(self) -> None:
        payload = _structured_nepc_payload()
        payload["constraints"] = [
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
        ]
        request = DispatchRequest(
            raw_text=("数据审计项目发布正式 release 前不要下载或分析数据，先研究 NEPC。")
        )
        intent = StructuredResearchIntentExtractor(_FakeIntentClient(payload)).extract(
            request,
            request.raw_text,
            self.dispatcher.dispatch(request),
        )
        self.assertEqual(intent.constraints, tuple(payload["constraints"]))

    def test_structured_intent_canonicalizes_provider_constraint_prose(self) -> None:
        payload = _structured_nepc_payload()
        prose = "Do not analyze public data before a DatasetPassport is verified."
        payload["constraints"] = [prose]
        request = DispatchRequest(raw_text="DatasetPassport verified 前不要分析数据，先研究 NEPC。")
        intent = StructuredResearchIntentExtractor(_FakeIntentClient(payload)).extract(
            request,
            request.raw_text,
            self.dispatcher.dispatch(request),
        )
        self.assertEqual(
            intent.constraints,
            (prose,),
        )

    def test_development_case_set(self) -> None:
        path = PROJECT_ROOT / "eval" / "dev" / "cases" / "decomposition_v0.1.jsonl"
        cases = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(cases), 9)
        for case in cases:
            with self.subTest(case_id=case["id"]):
                graph = self._decompose(case["raw_text"])
                self.assertEqual(graph.status.value, case["expected_status"])
                self.assertGreaterEqual(len(graph.nodes), case["min_nodes"])
                selected = {item.playbook_id for item in graph.selected_playbooks}
                self.assertTrue(set(case["required_playbooks"]).issubset(selected))

    def test_graph_matches_declared_top_level_schema_contract(self) -> None:
        graph = self._decompose("神经内分泌前列腺癌有什么特征？").to_dict()
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "research_question_graph.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(set(graph), set(schema["required"]))
        self.assertEqual(graph["schema_version"], "1.0.0")
        self.assertIn(graph["status"], schema["properties"]["status"]["enum"])

    def test_structured_intent_alone_does_not_claim_model_composed_graph(self) -> None:
        extractor = StructuredResearchIntentExtractor(_FakeIntentClient(_structured_nepc_payload()))
        decomposer = ScientificDecomposer(
            intent_extractor=extractor,
            registry_path=REGISTRY_PATH,
        )
        request = DispatchRequest(raw_text="请系统研究 NEPC 的特征。")
        graph = decomposer.decompose(request, self.dispatcher.dispatch(request))
        self.assertEqual(graph.source, DecompositionSource.PLAYBOOK_FALLBACK)
        self.assertEqual(graph.intent.confidence, 0.91)
        self.assertIn(
            "MODEL_SCIENTIFIC_REVIEW_REQUIRED",
            {item.code for item in graph.validation_results},
        )

    def test_structured_question_composer_selects_axes_and_closes_dependencies(self) -> None:
        extractor = StructuredResearchIntentExtractor(_FakeIntentClient(_structured_nepc_payload()))
        composer = StructuredQuestionGraphComposer(
            _FakeQuestionGraphClient(
                {
                    "selected_nodes": [
                        {
                            "node_id": ("disease_entity_nepc_characteristics__lineage_evolution"),
                            "question": "哪些证据能够区分 NEPC 谱系状态与真实转变？",
                            "why_included": "用户问题要求解释疾病演变，而非只描述表达。",
                            "selection_reason": "Directly addresses the requested scientific mechanism.",
                        }
                    ]
                }
            )
        )
        decomposer = ScientificDecomposer(
            intent_extractor=extractor,
            question_composer=composer,
            registry_path=REGISTRY_PATH,
        )
        request = DispatchRequest(raw_text="请系统研究 NEPC 的特征。")
        graph = decomposer.decompose(request, self.dispatcher.dispatch(request))
        self.assertEqual(graph.source, DecompositionSource.STRUCTURED_MODEL)
        self.assertEqual(len(graph.nodes), 2)
        node_ids = {node.node_id for node in graph.nodes}
        self.assertIn(
            "disease_entity_nepc_characteristics__definition_context",
            node_ids,
        )
        self.assertIn(
            "disease_entity_nepc_characteristics__lineage_evolution",
            node_ids,
        )
        self.assertNotIn(
            "MODEL_SCIENTIFIC_REVIEW_REQUIRED",
            {item.code for item in graph.validation_results},
        )

    def test_structured_composer_closes_cross_playbook_dependencies(self) -> None:
        extractor = StructuredResearchIntentExtractor(
            _FakeIntentClient(_structured_tp53_pfs_payload())
        )
        composer = StructuredQuestionGraphComposer(
            _FakeQuestionGraphClient(
                {
                    "selected_nodes": [
                        {
                            "node_id": "single_gene_or_protein__evidence_landscape",
                            "question": "Which verified TP53-PFS evidence is available?",
                            "why_included": "This is the requested evidence question.",
                            "selection_reason": "Direct match to the TP53-PFS task.",
                        }
                    ]
                }
            )
        )
        decomposer = ScientificDecomposer(
            intent_extractor=extractor,
            question_composer=composer,
            registry_path=REGISTRY_PATH,
        )
        request = DispatchRequest(
            raw_text=(
                "In human prostate cancer, what evidence links TP53 alteration "
                "status to progression-free survival?"
            )
        )
        graph = decomposer.decompose(request, self.dispatcher.dispatch(request))
        nodes = {node.node_id: node for node in graph.nodes}

        self.assertEqual(
            set(nodes),
            {
                "biomarker_or_outcome__intended_use",
                "biomarker_or_outcome__population_endpoint",
                "single_gene_or_protein__identity_cross_species",
                "single_gene_or_protein__evidence_landscape",
            },
        )
        self.assertEqual(
            nodes["single_gene_or_protein__evidence_landscape"].dependencies,
            (
                "single_gene_or_protein__identity_cross_species",
                "biomarker_or_outcome__population_endpoint",
            ),
        )
        self.assertEqual(
            {(edge.source, edge.target, edge.relation) for edge in graph.edges},
            {
                (
                    "biomarker_or_outcome__intended_use",
                    "biomarker_or_outcome__population_endpoint",
                    "DEPENDS_ON",
                ),
                (
                    "single_gene_or_protein__identity_cross_species",
                    "single_gene_or_protein__evidence_landscape",
                    "DEPENDS_ON",
                ),
                (
                    "biomarker_or_outcome__population_endpoint",
                    "single_gene_or_protein__evidence_landscape",
                    "DEPENDS_ON",
                ),
            },
        )

    def test_human_only_intent_prunes_orthology_candidate(self) -> None:
        extractor = StructuredResearchIntentExtractor(
            _FakeIntentClient(_structured_tp53_pfs_payload())
        )
        decomposer = ScientificDecomposer(
            intent_extractor=extractor,
            registry_path=REGISTRY_PATH,
        )
        request = DispatchRequest(raw_text="Study human TP53 evidence in prostate cancer and PFS.")
        graph = decomposer.decompose(request, self.dispatcher.dispatch(request))
        identity = next(
            node
            for node in graph.nodes
            if node.node_id == "single_gene_or_protein__identity_cross_species"
        )

        self.assertNotIn("orthology_records", identity.evidence_needs)
        self.assertNotIn(
            "orthology_resolution",
            identity.candidate_capability_classes,
        )

    def test_human_only_scope_is_case_insensitive(self) -> None:
        payload = _structured_tp53_pfs_payload()
        payload["context"]["species_model"]["values"] = ["Human"]  # type: ignore[index]
        extractor = StructuredResearchIntentExtractor(_FakeIntentClient(payload))
        decomposer = ScientificDecomposer(
            intent_extractor=extractor,
            registry_path=REGISTRY_PATH,
        )
        request = DispatchRequest(raw_text="Study Human TP53 evidence in prostate cancer.")
        graph = decomposer.decompose(request, self.dispatcher.dispatch(request))
        identity = next(
            node
            for node in graph.nodes
            if node.node_id == "single_gene_or_protein__identity_cross_species"
        )

        self.assertNotIn("orthology_records", identity.evidence_needs)
        self.assertNotIn(
            "orthology_resolution",
            identity.candidate_capability_classes,
        )

    def test_human_scope_does_not_empty_an_orthology_only_axis(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            registry_path = Path(temp_dir)
            for source in REGISTRY_PATH.glob("*.json"):
                payload = json.loads(source.read_text(encoding="utf-8"))
                if source.name == "single_gene_or_protein.json":
                    identity = payload["axes"][0]
                    identity["evidence_needs"] = ["orthology_records"]
                    identity["candidate_capability_classes"] = ["orthology_resolution"]
                (registry_path / source.name).write_text(
                    json.dumps(payload),
                    encoding="utf-8",
                )
            extractor = StructuredResearchIntentExtractor(
                _FakeIntentClient(_structured_tp53_pfs_payload())
            )
            graph = ScientificDecomposer(
                intent_extractor=extractor,
                registry_path=registry_path,
            ).decompose(
                DispatchRequest(raw_text="Study human TP53 evidence in prostate cancer."),
                self.dispatcher.dispatch(
                    DispatchRequest(raw_text="Study human TP53 evidence in prostate cancer.")
                ),
            )
            identity = next(
                node
                for node in graph.nodes
                if node.node_id == "single_gene_or_protein__identity_cross_species"
            )

            self.assertEqual(identity.evidence_needs, ("orthology_records",))
            self.assertNotIn(
                "MISSING_EVIDENCE_NEEDS",
                {item.code for item in graph.validation_results},
            )

    def test_cross_playbook_dependency_cycle_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            registry_path = Path(temp_dir)
            for source in REGISTRY_PATH.glob("*.json"):
                payload = json.loads(source.read_text(encoding="utf-8"))
                if source.name == "biomarker_or_outcome.json":
                    intended_use = payload["axes"][0]
                    intended_use["dependency_dedupe_keys"] = ["evidence_landscape"]
                (registry_path / source.name).write_text(
                    json.dumps(payload),
                    encoding="utf-8",
                )
            extractor = StructuredResearchIntentExtractor(
                _FakeIntentClient(_structured_tp53_pfs_payload())
            )
            request = DispatchRequest(
                raw_text="Study human TP53 evidence in prostate cancer and PFS."
            )
            graph = ScientificDecomposer(
                intent_extractor=extractor,
                registry_path=registry_path,
            ).decompose(request, self.dispatcher.dispatch(request))

            self.assertEqual(graph.status, GraphStatus.INVALID)
            self.assertIn(
                "CYCLIC_DEPENDENCY",
                {item.code for item in graph.validation_results},
            )

    def test_structured_question_composer_rejects_axis_outside_retrieved_playbooks(
        self,
    ) -> None:
        composer = StructuredQuestionGraphComposer(
            _FakeQuestionGraphClient(
                {
                    "selected_nodes": [
                        {
                            "node_id": "invented__axis",
                            "question": "Invented question",
                            "why_included": "Invented reason",
                            "selection_reason": "Invented selection",
                        }
                    ]
                }
            )
        )
        request = DispatchRequest(raw_text="神经内分泌前列腺癌有什么特征？")
        dispatch = self.dispatcher.dispatch(request)
        intent = HeuristicResearchIntentExtractor().extract(
            request,
            "神经内分泌前列腺癌有什么特征?",
            dispatch,
        )
        playbooks = PlaybookRegistry(REGISTRY_PATH).select(
            intent,
            dispatch.suggested_playbooks,
        )
        with self.assertRaises(QuestionGraphCompositionError):
            composer.compose(intent, playbooks)

    def test_structured_intent_adapter_rejects_missing_context(self) -> None:
        extractor = StructuredResearchIntentExtractor(
            _FakeIntentClient(
                {
                    "confidence": 0.9,
                    "subjects": [],
                    "question_types": ["characteristics"],
                }
            )
        )
        request = DispatchRequest(raw_text="研究 NEPC。")
        with self.assertRaises(IntentExtractionError):
            extractor.extract(
                request,
                request.raw_text,
                self.dispatcher.dispatch(request),
            )


if __name__ == "__main__":
    unittest.main()
