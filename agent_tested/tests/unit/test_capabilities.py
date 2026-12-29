from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import jsonschema

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.capabilities.models import (
    CapabilityCandidateRejectionCode,
    CapabilityClassImplementationStatus,
    CapabilityRetrievalStatus,
    NodeCapabilityMatchStatus,
)
from pca_research_agent.capabilities.registry import (
    CapabilityRegistry,
    CapabilityRegistryError,
)
from pca_research_agent.capabilities.retriever import (
    CapabilityRetrievalError,
    CapabilityRetriever,
)
from pca_research_agent.decomposition.models import (
    ContextValue,
    GraphStatus,
    InformationStatus,
    ResearchSubject,
)
from pca_research_agent.decomposition.playbooks import PlaybookRegistry
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.review.service import ScientificReviewer

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _ReviewClient:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def review_question_graph(self, payload: object) -> dict[str, object]:
        del payload
        return self.payload


def _graph():
    request = DispatchRequest(raw_text="神经内分泌前列腺癌有什么特征？")
    return ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )


def _approved_review(graph):
    payload = {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} is adequate.",
                "affected_node_ids": [],
            }
            for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
        ],
        "node_reviews": [
            {
                "node_id": node.node_id,
                "verdict": "KEEP",
                "rationale": "The node is relevant.",
                "revised_question": None,
            }
            for node in graph.nodes
        ],
        "missing_questions": [],
        "clarification_questions": [],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": "The graph may enter capability retrieval.",
    }
    return ScientificReviewer(_ReviewClient(payload)).review(graph)


def _focused_graph(
    *,
    raw_text: str,
    capability_class: str,
    question: str,
    subject_names: tuple[str, ...],
    question_types: tuple[str, ...],
    endpoint: str | None = None,
):
    request = DispatchRequest(raw_text=raw_text)
    graph = ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )
    source = next(
        node
        for node in graph.nodes
        if capability_class in node.candidate_capability_classes
    )
    subjects = tuple(
        ResearchSubject(
            input_name=name,
            subject_type="gene_or_protein",
            normalized_name=name,
        )
        for name in subject_names
    )
    context = replace(
        graph.intent.context,
        clinical_endpoint=(
            ContextValue(
                values=(endpoint,),
                status=InformationStatus.EXPLICIT,
                evidence=(endpoint,),
            )
            if endpoint is not None
            else ContextValue()
        ),
    )
    intent = replace(
        graph.intent,
        subjects=subjects,
        question_types=question_types,
        context=context,
        critical_ambiguities=(),
    )
    node = replace(
        source,
        question=question,
        candidate_capability_classes=(capability_class,),
        dependencies=(),
    )
    graph_key = hashlib.sha256(
        f"{raw_text}|{capability_class}|{question}|{subject_names}|{endpoint}".encode()
    ).hexdigest()[:16]
    return replace(
        graph,
        graph_id=f"rqg_{graph_key}",
        status=GraphStatus.CANDIDATE,
        next_stage="SCIENTIFIC_REVIEW",
        intent=intent,
        nodes=(node,),
        edges=(),
        clarification_questions=(),
    )


def _rejection_codes(result) -> set[CapabilityCandidateRejectionCode]:
    return {
        reason.code
        for match in result.node_matches
        for rejection in match.rejected_candidates
        for reason in rejection.reasons
    }


class CapabilityRegistryTests(unittest.TestCase):
    def test_analysis_workflow_identity_must_match_exact_capability(self) -> None:
        registry = AnalysisWorkflowRegistry()
        registry._registrations = (
            replace(registry._registrations[0], workflow_version="9.9.9"),
            *registry._registrations[1:],
        )

        with self.assertRaisesRegex(
            AnalysisWorkflowRegistryError,
            "workflow ID/version to match the exact Capability",
        ):
            registry._validate()

    def test_catalog_covers_every_playbook_capability_class(self) -> None:
        capability_registry = CapabilityRegistry()
        playbooks = PlaybookRegistry()
        referenced = {
            capability_class
            for playbook in playbooks.all()
            for axis in playbook.axes
            for capability_class in axis.candidate_capability_classes
        }
        registered = {item.class_id for item in capability_registry.classes()}
        self.assertEqual(len(registered), 68)
        self.assertTrue(referenced.issubset(registered))
        self.assertEqual(
            registered - referenced,
            {
                "evidence_appraisal_readiness",
                "evidence_appraisal_target_dossier",
                "evidence_body_of_evidence_assembly",
                "evidence_robins_e_domain_appraisal_draft",
                "evidence_robins_e_domain_adjudication",
                "evidence_claim_direction_screening",
                "evidence_full_text_method_resolution",
                "evidence_grade_certainty_assessment",
                "evidence_claim_ledger_admission",
                "analysis_result_claim_ledger_admission",
                "analysis_result_report_consumption",
                "claim_ledger_report_consumption",
                "research_report_assembly",
                "combined_research_report_assembly",
                "cross_source_inference_admission",
                "inference_hypothesis_report_consumption",
                "integrated_research_report_assembly",
                "evidence_method_material_resolution",
                "evidence_relevance_screening",
                "survival_result_verification",
            },
        )

    def test_catalog_does_not_claim_unimplemented_capabilities(self) -> None:
        registry = CapabilityRegistry()
        self.assertEqual(len(registry.capabilities()), 32)
        self.assertEqual(
            {item.capability_id for item in registry.capabilities()},
            {
                "pca.evidence.pubmed_search",
                "pca.evidence.pubmed_citation_verification",
                "pca.evidence.pubmed_claim_direction_screening",
                "pca.evidence.pubmed_evidence_appraisal_readiness",
                "pca.evidence.pubmed_full_text_method_resolution",
                "pca.evidence.pubmed_relevance_screening",
                "pca.evidence.official_method_material_resolution",
                "pca.evidence.appraisal_target_dossier",
                "pca.evidence.body_of_evidence_assembly",
                "pca.evidence.synthesis_execution",
                "pca.evidence.grade_certainty_assessment",
                "pca.claim_ledger.evidence_admission",
                "pca.claim_ledger.analysis_result_admission",
                "pca.reporting.claim_ledger_analysis_result_consumption",
                "pca.reporting.claim_ledger_evidence_consumption",
                "pca.reporting.research_report_assembly",
                "pca.reporting.combined_research_report_assembly",
                "pca.claim_ledger.cross_source_inference_admission",
                "pca.reporting.claim_ledger_inference_hypothesis_consumption",
                "pca.reporting.integrated_research_report_assembly",
                "pca.evidence.robins_e_domain_appraisal_draft",
                "pca.evidence.robins_e_domain_adjudication",
                "pca.genomics.spop_erg_mutual_exclusivity",
                "pca.survival.tp53_pfs",
                "pca.survival.cox_lifelines_verifier",
                "pca.recipe.cohort_selection",
                "pca.recipe.genomic_association",
                "pca.recipe.survival_cox",
                "pca.recipe.differential_expression",
                "pca.recipe.preranked_enrichment",
                "pca.recipe.single_cell_preprocess",
            },
        )
        self.assertEqual(
            {
                item.version
                for item in registry.capabilities()
                if item.capability_id == "pca.survival.cox_lifelines_verifier"
            },
            {"0.1.0", "0.1.1"},
        )
        self.assertEqual(
            {(item.capability_id, item.version) for item in registry.capabilities()
             if item.capability_id.startswith("pca.recipe.")},
            {
                ("pca.recipe.cohort_selection", "0.1.0"),
                ("pca.recipe.genomic_association", "0.1.0"),
                ("pca.recipe.survival_cox", "0.1.0"),
                ("pca.recipe.differential_expression", "0.1.0"),
                ("pca.recipe.preranked_enrichment", "0.1.0"),
                ("pca.recipe.single_cell_preprocess", "0.1.0"),
            },
        )
        implemented_classes = {
            "bulk_analysis",
            "cohort_validation",
            "enrichment_analysis",
            "single_cell_analysis",
            "evidence_search",
            "citation_verification",
            "evidence_appraisal_readiness",
            "evidence_appraisal_target_dossier",
            "evidence_body_of_evidence_assembly",
            "evidence_robins_e_domain_appraisal_draft",
            "evidence_robins_e_domain_adjudication",
            "evidence_claim_direction_screening",
            "evidence_full_text_method_resolution",
            "evidence_grade_certainty_assessment",
            "evidence_claim_ledger_admission",
            "analysis_result_claim_ledger_admission",
            "analysis_result_report_consumption",
            "claim_ledger_report_consumption",
            "research_report_assembly",
            "combined_research_report_assembly",
            "cross_source_inference_admission",
            "inference_hypothesis_report_consumption",
            "integrated_research_report_assembly",
            "evidence_method_material_resolution",
            "evidence_relevance_screening",
            "evidence_synthesis",
            "genomic_analysis",
            "survival_analysis",
            "survival_result_verification",
        }
        self.assertTrue(
            all(
                item.implementation_status
                is CapabilityClassImplementationStatus.NO_REGISTERED_IMPLEMENTATION
                for item in registry.classes()
                if item.class_id not in implemented_classes
            )
        )
        for class_id in implemented_classes:
            self.assertEqual(
                registry.get_class(class_id).implementation_status,
                CapabilityClassImplementationStatus.REGISTERED_IMPLEMENTATION,
            )

    def test_unknown_class_lookup_fails_closed(self) -> None:
        with self.assertRaisesRegex(CapabilityRegistryError, "Unknown capability class"):
            CapabilityRegistry().find_by_class("invented_analysis")

    def test_available_label_without_runnable_artifacts_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir)
            shutil.copyfile(
                PROJECT_ROOT / "registry" / "capabilities" / "classes.json",
                path / "classes.json",
            )
            fake = {
                "schema_version": "1.0.0",
                "capability_id": "pca.fake.evidence_search",
                "version": "0.1.0",
                "name": "Fake evidence search",
                "description": "A deliberately invalid test descriptor.",
                "capability_class": "evidence_search",
                "maturity": "AVAILABLE",
                "supported_subject_types": ["*"],
                "supported_question_types": ["*"],
                "input_types": ["ResearchQuestionNode"],
                "output_types": ["EvidenceManifest"],
                "prerequisites": [],
                "adapter": None,
                "workflow": None,
                "tool_ids": [],
                "resource_ids": [],
                "validator_ids": [],
                "guardrail_ids": [],
                "distribution_mode": "REMOTE_API",
                "execution_mode": "REMOTE_API",
                "network_required": True,
                "known_failure_modes": [],
                "fallback_capability_ids": [],
                "test_evidence": [],
                "availability_reason": "Invalid test fixture.",
            }
            (path / "fake.json").write_text(
                json.dumps(fake),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(CapabilityRegistryError, "adapter or workflow"):
                CapabilityRegistry(registry_path=path)

    def test_pending_review_blocks_capability_retrieval(self) -> None:
        graph = _graph()
        pending = ScientificReviewer().review(graph)
        result = CapabilityRetriever().retrieve(graph, pending)
        self.assertEqual(result.status, CapabilityRetrievalStatus.BLOCKED)
        self.assertFalse(result.can_build_plan)
        self.assertEqual(result.next_stage, "SCIENTIFIC_REVIEW")

    def test_approved_graph_reports_partial_experimental_coverage(self) -> None:
        graph = _graph()
        review = _approved_review(graph)
        result = CapabilityRetriever().retrieve(graph, review)
        self.assertEqual(
            result.status,
            CapabilityRetrievalStatus.PARTIAL,
        )
        self.assertFalse(result.can_build_plan)
        self.assertEqual(len(result.node_matches), len(graph.nodes))
        self.assertTrue(any(match.candidates for match in result.node_matches))
        self.assertTrue(any(match.unmatched_classes for match in result.node_matches))

    def test_review_for_another_graph_is_rejected(self) -> None:
        graph = _graph()
        review = replace(_approved_review(graph), graph_id="rqg_other")
        with self.assertRaisesRegex(CapabilityRetrievalError, "does not match"):
            CapabilityRetriever().retrieve(graph, review)

    def test_brca2_question_cannot_select_tp53_pfs(self) -> None:
        graph = _focused_graph(
            raw_text="分析 BRCA2 与 PFS 的关系。",
            capability_class="survival_analysis",
            question="Is BRCA2 status associated with PFS in TCGA-PRAD?",
            subject_names=("BRCA2",),
            question_types=("prognosis", "analysis"),
            endpoint="PFS",
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            {(candidate.capability_id, candidate.version)
             for candidate in result.node_matches[0].candidates},
            {("pca.recipe.survival_cox", "0.1.0")},
        )
        self.assertFalse(result.node_matches[0].unmatched_classes)
        self.assertEqual(
            result.node_matches[0].rejected_candidates[0].capability_class,
            "survival_analysis",
        )
        self.assertIn(
            CapabilityCandidateRejectionCode.REQUIRED_SUBJECT_MISSING_FROM_INTENT,
            _rejection_codes(result),
        )

    def test_tp53_pfs_question_selects_exact_survival_capability(self) -> None:
        graph = _focused_graph(
            raw_text="分析 TP53 与 PFS 的关系。",
            capability_class="survival_analysis",
            question="Is TP53 status associated with PFS in TCGA-PRAD?",
            subject_names=("TP53",),
            question_types=("prognosis", "analysis"),
            endpoint="PFS",
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            [candidate.capability_id for candidate in result.node_matches[0].candidates],
            ["pca.recipe.survival_cox", "pca.survival.tp53_pfs"],
        )
        self.assertFalse(result.node_matches[0].rejected_candidates)

    def test_tp53_bcr_question_rejects_pfs_capability(self) -> None:
        graph = _focused_graph(
            raw_text="分析 TP53 与 BCR 的关系。",
            capability_class="survival_analysis",
            question="Is TP53 status associated with BCR in TCGA-PRAD?",
            subject_names=("TP53",),
            question_types=("prognosis", "analysis"),
            endpoint="BCR",
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            {(candidate.capability_id, candidate.version)
             for candidate in result.node_matches[0].candidates},
            {("pca.recipe.survival_cox", "0.1.0")},
        )
        self.assertIn(
            CapabilityCandidateRejectionCode.REQUIRED_CONTEXT_MISMATCH,
            _rejection_codes(result),
        )

    def test_tp53_mixed_bcr_pfs_context_rejects_pfs_capability(self) -> None:
        graph = _focused_graph(
            raw_text="分析 TP53 与 BCR、PFS 的关系。",
            capability_class="survival_analysis",
            question="Is TP53 status associated with BCR and PFS in TCGA-PRAD?",
            subject_names=("TP53",),
            question_types=("prognosis", "analysis"),
            endpoint="PFS",
        )
        graph = replace(
            graph,
            intent=replace(
                graph.intent,
                context=replace(
                    graph.intent.context,
                    clinical_endpoint=ContextValue(
                        values=("BCR", "PFS"),
                        status=InformationStatus.EXPLICIT,
                        evidence=("BCR", "PFS"),
                    ),
                ),
            ),
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            {(candidate.capability_id, candidate.version)
             for candidate in result.node_matches[0].candidates},
            {("pca.recipe.survival_cox", "0.1.0")},
        )
        self.assertIn(
            CapabilityCandidateRejectionCode.REQUIRED_CONTEXT_MISMATCH,
            _rejection_codes(result),
        )

    def test_natural_tp53_mixed_endpoints_cannot_select_pfs_capability(self) -> None:
        request = DispatchRequest(
            raw_text="系统研究 TP53 与前列腺癌 PFS 和生化复发的预后关系。"
        )
        graph = ScientificDecomposer().decompose(
            request,
            Dispatcher().dispatch(request),
        )
        self.assertEqual(
            set(graph.intent.context.clinical_endpoint.values),
            {"BCR", "PFS"},
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertFalse(
            any(
                candidate.capability_id == "pca.survival.tp53_pfs"
                for match in result.node_matches
                for candidate in match.candidates
            )
        )
        self.assertIn(
            CapabilityCandidateRejectionCode.REQUIRED_CONTEXT_MISMATCH,
            _rejection_codes(result),
        )

    def test_tp53_inferred_pfs_context_rejects_pfs_capability(self) -> None:
        graph = _focused_graph(
            raw_text="分析 TP53 的预后关系。",
            capability_class="survival_analysis",
            question="Is TP53 status associated with PFS in TCGA-PRAD?",
            subject_names=("TP53",),
            question_types=("prognosis", "analysis"),
            endpoint="PFS",
        )
        graph = replace(
            graph,
            intent=replace(
                graph.intent,
                context=replace(
                    graph.intent.context,
                    clinical_endpoint=ContextValue(
                        values=("PFS",),
                        status=InformationStatus.INFERRED,
                        evidence=("model_inference",),
                    ),
                ),
            ),
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            {(candidate.capability_id, candidate.version)
             for candidate in result.node_matches[0].candidates},
            {("pca.recipe.survival_cox", "0.1.0")},
        )
        self.assertIn(
            CapabilityCandidateRejectionCode.REQUIRED_CONTEXT_STATUS_MISMATCH,
            _rejection_codes(result),
        )

    def test_tp53_intent_without_tp53_node_rejects_pfs_capability(self) -> None:
        graph = _focused_graph(
            raw_text="比较 TP53 与 BRCA2 的预后关系。",
            capability_class="survival_analysis",
            question="Is BRCA2 status associated with PFS in TCGA-PRAD?",
            subject_names=("TP53", "BRCA2"),
            question_types=("prognosis", "analysis"),
            endpoint="PFS",
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertIn(
            CapabilityCandidateRejectionCode.REQUIRED_SUBJECT_MISSING_FROM_NODE,
            _rejection_codes(result),
        )

    def test_spop_only_rejects_spop_erg_capability(self) -> None:
        graph = _focused_graph(
            raw_text="分析 SPOP 的基因组特征。",
            capability_class="genomic_analysis",
            question="What genomic alterations involve SPOP in prostate cancer?",
            subject_names=("SPOP",),
            question_types=("genomic", "analysis"),
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            {(candidate.capability_id, candidate.version)
             for candidate in result.node_matches[0].candidates},
            {("pca.recipe.genomic_association", "0.1.0")},
        )
        self.assertIn(
            CapabilityCandidateRejectionCode.REQUIRED_SUBJECT_MISSING_FROM_INTENT,
            _rejection_codes(result),
        )

    def test_rejected_class_plus_candidate_class_is_partial(self) -> None:
        graph = _focused_graph(
            raw_text="分析 SPOP 的基因组特征并检索证据。",
            capability_class="genomic_analysis",
            question="What genomic alterations involve SPOP in prostate cancer?",
            subject_names=("SPOP",),
            question_types=("genomic", "evidence_landscape"),
        )
        graph = replace(
            graph,
            nodes=(
                replace(
                    graph.nodes[0],
                    candidate_capability_classes=(
                        "genomic_analysis",
                        "evidence_search",
                    ),
                ),
            ),
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        match = result.node_matches[0]
        self.assertEqual(match.status, NodeCapabilityMatchStatus.EXPERIMENTAL_ONLY)
        self.assertFalse(match.unmatched_classes)
        self.assertEqual(
            {candidate.capability_class for candidate in match.candidates},
            {"evidence_search", "genomic_analysis"},
        )
        self.assertEqual(
            {(candidate.capability_id, candidate.version) for candidate in match.candidates},
            {("pca.evidence.pubmed_search", "0.2.0"),
             ("pca.recipe.genomic_association", "0.1.0")},
        )
        self.assertEqual(
            {rejection.capability_class for rejection in match.rejected_candidates},
            {"genomic_analysis"},
        )

    def test_spop_and_erg_question_selects_exact_genomic_capability(self) -> None:
        graph = _focused_graph(
            raw_text="分析 SPOP 与 ERG 的互斥关系。",
            capability_class="genomic_analysis",
            question="Are SPOP mutations and ERG structural variants mutually exclusive?",
            subject_names=("SPOP", "ERG"),
            question_types=("genomic", "analysis"),
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            [candidate.capability_id for candidate in result.node_matches[0].candidates],
            ["pca.genomics.spop_erg_mutual_exclusivity", "pca.recipe.genomic_association"],
        )

    def test_natural_spop_erg_input_reaches_exact_genomic_capability(self) -> None:
        request = DispatchRequest(
            raw_text="系统研究 SPOP 与 ERG 在前列腺癌中的互斥关系。"
        )
        graph = ScientificDecomposer().decompose(
            request,
            Dispatcher().dispatch(request),
        )
        self.assertIn("genomic", graph.intent.question_types)
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertTrue(
            any(
                candidate.capability_id
                == "pca.genomics.spop_erg_mutual_exclusivity"
                for match in result.node_matches
                for candidate in match.candidates
            )
        )

    def test_natural_tp53_pfs_input_reaches_exact_survival_capability(self) -> None:
        request = DispatchRequest(
            raw_text="分析 TP53 与前列腺癌 PFS 的预后关系。"
        )
        graph = ScientificDecomposer().decompose(
            request,
            Dispatcher().dispatch(request),
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertTrue(
            any(
                candidate.capability_id == "pca.survival.tp53_pfs"
                for match in result.node_matches
                for candidate in match.candidates
            )
        )

    def test_wildcard_pubmed_capability_remains_applicable(self) -> None:
        graph = _focused_graph(
            raw_text="检索 BRCA2 文献。",
            capability_class="evidence_search",
            question="What evidence links BRCA2 to prostate cancer?",
            subject_names=("BRCA2",),
            question_types=("evidence_landscape",),
        )
        result = CapabilityRetriever().retrieve(graph, _approved_review(graph))
        self.assertEqual(
            [candidate.capability_id for candidate in result.node_matches[0].candidates],
            ["pca.evidence.pubmed_search"],
        )

    def test_retrieval_matches_top_level_schema_contract(self) -> None:
        graph = _graph()
        payload = (
            CapabilityRetriever()
            .retrieve(
                graph,
                _approved_review(graph),
            )
            .to_dict()
        )
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "capability_retrieval.schema.json").read_text(
                encoding="utf-8"
            )
        )
        jsonschema.validate(json.loads(json.dumps(payload)), schema)
        self.assertEqual(set(payload), set(schema["required"]))
        self.assertIn(payload["status"], schema["properties"]["status"]["enum"])

    def test_class_catalog_matches_top_level_schema_contract(self) -> None:
        catalog = json.loads(
            (PROJECT_ROOT / "registry" / "capabilities" / "classes.json").read_text(
                encoding="utf-8"
            )
        )
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "capability_class_catalog.schema.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(set(catalog), set(schema["required"]))
        self.assertEqual(catalog["schema_version"], "1.0.0")

    def test_selection_policy_registry_matches_schema_and_catalog(self) -> None:
        policy = json.loads(
            (
                PROJECT_ROOT
                / "registry"
                / "capability_policies"
                / "selection.json"
            ).read_text(encoding="utf-8")
        )
        schema = json.loads(
            (
                PROJECT_ROOT
                / "schemas"
                / "capability_selection_policy_registry.schema.json"
            ).read_text(encoding="utf-8")
        )
        jsonschema.validate(policy, schema)
        self.assertEqual(policy["registry_version"], CapabilityRegistry().registry_version)

    def test_selection_policy_unknown_capability_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            capability_root = root / "capabilities"
            policy_root = root / "capability_policies"
            shutil.copytree(
                PROJECT_ROOT / "registry" / "capabilities",
                capability_root,
            )
            shutil.copytree(
                PROJECT_ROOT / "registry" / "capability_policies",
                policy_root,
            )
            policy_path = policy_root / "selection.json"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            policy["policies"][0]["capability_id"] = "pca.unknown.capability"
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(
                CapabilityRegistryError,
                "unknown Capability version",
            ):
                CapabilityRegistry(
                    registry_path=capability_root,
                    selection_policy_registry_path=policy_path,
                )

    def test_selection_policy_catalog_version_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            capability_root = root / "capabilities"
            policy_root = root / "capability_policies"
            shutil.copytree(PROJECT_ROOT / "registry" / "capabilities", capability_root)
            shutil.copytree(
                PROJECT_ROOT / "registry" / "capability_policies",
                policy_root,
            )
            policy_path = policy_root / "selection.json"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            policy["registry_version"] = "mismatched-version"
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(
                CapabilityRegistryError,
                "version does not match",
            ):
                CapabilityRegistry(
                    registry_path=capability_root,
                    selection_policy_registry_path=policy_path,
                )

    def test_missing_unconstrained_declaration_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            capability_root = root / "capabilities"
            policy_root = root / "capability_policies"
            shutil.copytree(PROJECT_ROOT / "registry" / "capabilities", capability_root)
            shutil.copytree(
                PROJECT_ROOT / "registry" / "capability_policies",
                policy_root,
            )
            policy_path = policy_root / "selection.json"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            policy["unconstrained_capabilities"] = [
                item
                for item in policy["unconstrained_capabilities"]
                if item["capability_id"] != "pca.evidence.pubmed_search"
            ]
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(
                CapabilityRegistryError,
                "requires either an explicit selection policy",
            ):
                CapabilityRegistry(
                    registry_path=capability_root,
                    selection_policy_registry_path=policy_path,
                )

    def test_empty_required_subject_policy_fails_schema_and_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            capability_root = root / "capabilities"
            policy_root = root / "capability_policies"
            shutil.copytree(PROJECT_ROOT / "registry" / "capabilities", capability_root)
            shutil.copytree(
                PROJECT_ROOT / "registry" / "capability_policies",
                policy_root,
            )
            policy_path = policy_root / "selection.json"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            policy["policies"][0]["required_all_subjects"] = []
            schema = json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "capability_selection_policy_registry.schema.json"
                ).read_text(encoding="utf-8")
            )
            with self.assertRaises(jsonschema.ValidationError):
                jsonschema.validate(policy, schema)
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(
                CapabilityRegistryError,
                "Invalid required subjects",
            ):
                CapabilityRegistry(
                    registry_path=capability_root,
                    selection_policy_registry_path=policy_path,
                )

    def test_capabilities_match_descriptor_schema_contract(self) -> None:
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "capability_descriptor.schema.json").read_text(
                encoding="utf-8"
            )
        )
        for filename, capability_class in (
            ("pubmed_evidence_search.json", "evidence_search"),
            (
                "pubmed_citation_verification.json",
                "citation_verification",
            ),
            (
                "pubmed_relevance_screening.json",
                "evidence_relevance_screening",
            ),
            (
                "pubmed_claim_direction_screening.json",
                "evidence_claim_direction_screening",
            ),
            (
                "pubmed_evidence_appraisal_readiness.json",
                "evidence_appraisal_readiness",
            ),
            (
                "pubmed_full_text_method_resolution.json",
                "evidence_full_text_method_resolution",
            ),
            (
                "official_method_material_resolution.json",
                "evidence_method_material_resolution",
            ),
            (
                "appraisal_target_dossier.json",
                "evidence_appraisal_target_dossier",
            ),
            (
                "robins_e_domain_appraisal_draft.json",
                "evidence_robins_e_domain_appraisal_draft",
            ),
            (
                "robins_e_domain_adjudication.json",
                "evidence_robins_e_domain_adjudication",
            ),
            (
                "claim_ledger_evidence_admission.json",
                "evidence_claim_ledger_admission",
            ),
            (
                "claim_ledger_analysis_result_admission.json",
                "analysis_result_claim_ledger_admission",
            ),
            (
                "combined_research_report_assembly.json",
                "combined_research_report_assembly",
            ),
            (
                "cross_source_inference_admission.json",
                "cross_source_inference_admission",
            ),
            (
                "claim_ledger_inference_hypothesis_consumption.json",
                "inference_hypothesis_report_consumption",
            ),
            (
                "integrated_research_report_assembly.json",
                "integrated_research_report_assembly",
            ),
            (
                "spop_erg_mutual_exclusivity.json",
                "genomic_analysis",
            ),
            (
                "tp53_pfs_survival.json",
                "survival_analysis",
            ),
            (
                "lifelines_cox_verifier.json",
                "survival_result_verification",
            ),
        ):
            descriptor = json.loads(
                (PROJECT_ROOT / "registry" / "capabilities" / filename).read_text(encoding="utf-8")
            )
            self.assertEqual(set(descriptor), set(schema["required"]))
            self.assertEqual(descriptor["maturity"], "EXPERIMENTAL")
            self.assertEqual(descriptor["capability_class"], capability_class)


if __name__ == "__main__":
    unittest.main()
