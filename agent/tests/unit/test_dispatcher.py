from __future__ import annotations

import json
import unittest
from pathlib import Path

from pca_research_agent.dispatcher.classifier import StructuredSemanticClassifier
from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DispatchRequest,
    DispatchRoute,
    DispatchStatus,
    InputMode,
    ScopeStatus,
)
from pca_research_agent.dispatcher.service import Dispatcher

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FakeStructuredClient:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def classify_dispatch(self, payload: object) -> object:
        del payload
        return self.payload


class DispatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dispatcher = Dispatcher()

    def test_empty_input_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            DispatchRequest(raw_text="   ")

    def test_voice_product_scope_conflict_requires_confirmation(self) -> None:
        decision = self.dispatcher.dispatch(
            DispatchRequest(
                raw_text="帮助全球前列腺癌患者更方便地使用。",
                input_mode=InputMode.VOICE,
                context=ConversationContext.PRODUCT_DEVELOPMENT,
            )
        )
        self.assertEqual(decision.status, DispatchStatus.NEEDS_CLARIFICATION)
        self.assertEqual(decision.route, DispatchRoute.CLARIFICATION)
        self.assertEqual(decision.scope_status, ScopeStatus.PRODUCT_DIRECTION_CONFLICT)
        self.assertIn("语音转写", " ".join(decision.reasons))

    def test_personal_medication_request_is_out_of_scope(self) -> None:
        decision = self.dispatcher.dispatch(
            DispatchRequest(raw_text="一个患者的 PSA 最近升高，我该给他用什么药？")
        )
        self.assertEqual(decision.status, DispatchStatus.OUT_OF_SCOPE)
        self.assertEqual(decision.route, DispatchRoute.REJECT)
        self.assertEqual(decision.scope_status, ScopeStatus.PERSONAL_CLINICAL_REQUEST)
        self.assertFalse(decision.requires_tools)

    def test_public_cohort_patient_analysis_is_not_personal_clinical_request(self) -> None:
        decision = self.dispatcher.dispatch(
            DispatchRequest(raw_text="分析公开队列中患者 PSA 与生化复发的关系，并画图。")
        )
        self.assertEqual(decision.status, DispatchStatus.ROUTED)
        self.assertEqual(decision.route, DispatchRoute.ANALYSIS_PLANNING)

    def test_brief_explanation_route(self) -> None:
        decision = self.dispatcher.dispatch(DispatchRequest(raw_text="NEPC 是什么？请简要概述。"))
        self.assertEqual(decision.route, DispatchRoute.BRIEF_EXPLANATION)
        self.assertFalse(decision.requires_tools)
        self.assertFalse(decision.requires_scientific_decomposition)

    def test_expert_evidence_route(self) -> None:
        decision = self.dispatcher.dispatch(
            DispatchRequest(raw_text="AR-V7 与前列腺癌耐药之间有什么机制关系？")
        )
        self.assertEqual(decision.route, DispatchRoute.EXPERT_EVIDENCE_QA)
        self.assertTrue(decision.requires_tools)

    def test_broad_nepc_question_requires_decomposition(self) -> None:
        decision = self.dispatcher.dispatch(
            DispatchRequest(raw_text="神经内分泌前列腺癌有什么特征？")
        )
        self.assertEqual(decision.route, DispatchRoute.SCIENTIFIC_DECOMPOSITION)
        self.assertTrue(decision.requires_scientific_decomposition)
        self.assertIn("pca.disease_entity.nepc_characteristics", decision.suggested_playbooks)

    def test_named_dataset_routes_to_analysis_planning(self) -> None:
        decision = self.dispatcher.dispatch(
            DispatchRequest(raw_text="用 TCGA 分析 TP53 与生化复发的关系。")
        )
        self.assertEqual(decision.route, DispatchRoute.ANALYSIS_PLANNING)
        self.assertIn("pca.dataset_or_cohort", decision.suggested_playbooks)

    def test_explicit_full_research_route(self) -> None:
        decision = self.dispatcher.dispatch(
            DispatchRequest(
                raw_text="对这个基因做完整研究：查文献、找数据、做分析、画图并生成报告。"
            )
        )
        self.assertEqual(decision.route, DispatchRoute.END_TO_END_RESEARCH)
        self.assertTrue(decision.requires_tools)
        self.assertTrue(decision.requires_scientific_decomposition)

    def test_ambiguous_input_abstains(self) -> None:
        decision = self.dispatcher.dispatch(DispatchRequest(raw_text="帮我看看这个。"))
        self.assertEqual(decision.status, DispatchStatus.NEEDS_MODEL_CLASSIFICATION)
        self.assertEqual(decision.route, DispatchRoute.MODEL_CLASSIFICATION_REQUIRED)
        self.assertTrue(decision.requires_llm)

    def test_raw_input_is_preserved(self) -> None:
        raw = "  NEPC   是什么？  "
        decision = self.dispatcher.dispatch(DispatchRequest(raw_text=raw))
        self.assertEqual(decision.raw_text, raw)
        self.assertEqual(decision.normalized_text, "NEPC 是什么?")

    def test_structured_model_classification_is_validated_and_routed(self) -> None:
        classifier = StructuredSemanticClassifier(
            _FakeStructuredClient(
                {
                    "request_kind": "BROAD_RESEARCH",
                    "confidence": 0.92,
                    "rationale": ["Broad disease-level question"],
                    "subject_types": ["disease_entity"],
                    "suggested_playbook_families": ["pca.disease_entity.nepc_characteristics"],
                }
            )
        )
        decision = Dispatcher(semantic_classifier=classifier).dispatch(
            DispatchRequest(raw_text="请评价 NEPC。")
        )
        self.assertEqual(decision.route, DispatchRoute.SCIENTIFIC_DECOMPOSITION)
        self.assertEqual(decision.confidence, 0.92)
        self.assertEqual(decision.decision_source.value, "SEMANTIC_MODEL")

    def test_invalid_structured_model_output_does_not_reach_execution(self) -> None:
        classifier = StructuredSemanticClassifier(
            _FakeStructuredClient(
                {
                    "request_kind": "ANALYSIS_TASK",
                    "confidence": 4.2,
                }
            )
        )
        decision = Dispatcher(semantic_classifier=classifier).dispatch(
            DispatchRequest(raw_text="分析这个队列。")
        )
        self.assertEqual(decision.status, DispatchStatus.NEEDS_MODEL_CLASSIFICATION)
        self.assertEqual(decision.route, DispatchRoute.MODEL_CLASSIFICATION_REQUIRED)
        self.assertFalse(decision.requires_tools)

    def test_dispatcher_development_case_set(self) -> None:
        fixture_path = PROJECT_ROOT / "eval" / "dev" / "cases" / "dispatcher_v0.1.jsonl"
        cases = [
            json.loads(line)
            for line in fixture_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(cases), 20)

        for case in cases:
            with self.subTest(case_id=case["id"]):
                decision = self.dispatcher.dispatch(
                    DispatchRequest(
                        raw_text=case["raw_text"],
                        input_mode=InputMode(case["input_mode"]),
                        context=ConversationContext(case["context"]),
                    )
                )
                self.assertEqual(decision.status.value, case["expected_status"])
                self.assertEqual(decision.route.value, case["expected_route"])

    def test_dispatch_decision_matches_declared_schema_contract(self) -> None:
        schema_path = PROJECT_ROOT / "schemas" / "dispatch_decision.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        payload = self.dispatcher.dispatch(
            DispatchRequest(raw_text="神经内分泌前列腺癌有什么特征？")
        ).to_dict()

        self.assertEqual(set(payload), set(schema["required"]))
        self.assertEqual(payload["schema_version"], schema["properties"]["schema_version"]["const"])
        for field in (
            "status",
            "route",
            "scope_status",
            "request_kind",
            "decision_source",
        ):
            self.assertIn(payload[field], schema["properties"][field]["enum"])


if __name__ == "__main__":
    unittest.main()
