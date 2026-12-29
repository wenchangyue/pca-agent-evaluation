from __future__ import annotations

import unittest
from dataclasses import replace

from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.execution_constraints import (
    DATA_ANALYSIS_PROHIBITED,
    DATA_DOWNLOAD_PROHIBITED,
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
    blocking_execution_constraints,
    capability_execution_scope,
    explicit_execution_constraints,
    normalize_execution_constraints,
    requires_dataset_passport_verification,
)
from pca_research_agent.planning.focus import (
    focused_plan_runtime_blocking_execution_constraints,
)
from tests.unit.test_focused_plan_compiler import _source


class ExplicitExecutionConstraintTests(unittest.TestCase):
    def test_recipe_survival_candidate_requires_passport_at_planning_time(self):
        graph, review = _source("系统研究 TP53 与前列腺癌 PFS 的预后关系。")
        retrieval = CapabilityRetriever().retrieve(graph, review)
        matches = tuple(
            replace(match, candidates=tuple(
                candidate for candidate in match.candidates
                if candidate.capability_id == "pca.recipe.survival_cox"
            ))
            for match in retrieval.node_matches
            if any(candidate.capability_id == "pca.recipe.survival_cox"
                   for candidate in match.candidates)
        )
        self.assertTrue(matches)
        self.assertIn(
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            focused_plan_runtime_blocking_execution_constraints(
                replace(retrieval, node_matches=matches), graph.intent
            ),
        )

    def test_chinese_audit_condition_preserves_both_actions(self) -> None:
        self.assertEqual(
            explicit_execution_constraints(
                "数据审计项目发布正式 release 前不要下载或分析数据。"
            ),
            (
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            ),
        )

    def test_english_audit_condition_preserves_both_actions(self) -> None:
        self.assertEqual(
            explicit_execution_constraints(
                "Do not download or analyze public data until the dataset audit "
                "release is available."
            ),
            (
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            ),
        )

    def test_contrast_marker_ends_negative_scope(self) -> None:
        self.assertEqual(
            explicit_execution_constraints(
                "Do not download the dataset, but analyze an approved local matrix."
            ),
            (DATA_DOWNLOAD_PROHIBITED,),
        )
        self.assertNotIn(
            DATA_ANALYSIS_PROHIBITED,
            explicit_execution_constraints(
                "Do not download the dataset, but analyze an approved local matrix."
            ),
        )

    def test_positive_request_does_not_create_a_restriction(self) -> None:
        self.assertEqual(
            explicit_execution_constraints("Download and analyze the approved dataset."),
            (),
        )

    def test_additional_direct_and_passive_prohibitions_are_preserved(self) -> None:
        self.assertEqual(
            explicit_execution_constraints("严禁下载或分析数据。"),
            (DATA_DOWNLOAD_PROHIBITED, DATA_ANALYSIS_PROHIBITED),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Downloading public data is not permitted until a "
                "DatasetPassport is verified."
            ),
            (DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Never download or analyze public data until the dataset audit release."
            ),
            (
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            ),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Public data analysis is prohibited until the audit release."
            ),
            (DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Proceed without downloading or analyzing public data."
            ),
            (DATA_DOWNLOAD_PROHIBITED, DATA_ANALYSIS_PROHIBITED),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Public data must not be analyzed before the DatasetPassport."
            ),
            (DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Do not perform statistical analysis on public data."
            ),
            (DATA_ANALYSIS_PROHIBITED,),
        )
        self.assertEqual(
            explicit_execution_constraints("Do not run any analysis."),
            (DATA_ANALYSIS_PROHIBITED,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Do not access or analyze public data."
            ),
            (DATA_DOWNLOAD_PROHIBITED, DATA_ANALYSIS_PROHIBITED),
        )
        self.assertEqual(
            explicit_execution_constraints("Data must never be downloaded."),
            (DATA_DOWNLOAD_PROHIBITED,),
        )

    def test_scope_stops_at_contrast_positive_branch_and_raw_newline(self) -> None:
        self.assertEqual(
            explicit_execution_constraints("不要下载数据，只做文献分析。"),
            (DATA_DOWNLOAD_PROHIBITED,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Compare TP53 groups without imputation. Download the TCGA PRAD "
                "cohort and analyze PFS."
            ),
            (),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Do not analyze data before 0.5 years of follow-up."
            ),
            (DATA_ANALYSIS_PROHIBITED,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "Do not download raw data.\nAnalyze published summary tables."
            ),
            (DATA_DOWNLOAD_PROHIBITED,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "数据审计已完成，但仍然不要下载数据。"
            ),
            (DATA_DOWNLOAD_PROHIBITED,),
        )

    def test_provider_prose_is_canonicalized_without_losing_the_prose(self) -> None:
        prose = "Do not analyze data before the DatasetPassport is verified."
        self.assertEqual(
            normalize_execution_constraints((prose,)),
            (
                prose,
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            ),
        )

    def test_common_chinese_light_verb_restrictions_are_preserved(self) -> None:
        for text, expected in (
            ("不用下载数据。", (DATA_DOWNLOAD_PROHIBITED,)),
            ("不需要下载数据。", (DATA_DOWNLOAD_PROHIBITED,)),
            ("不必下载数据。", (DATA_DOWNLOAD_PROHIBITED,)),
            ("不做数据分析。", (DATA_ANALYSIS_PROHIBITED,)),
            ("不进行分析。", (DATA_ANALYSIS_PROHIBITED,)),
        ):
            with self.subTest(text=text):
                self.assertEqual(explicit_execution_constraints(text), expected)

    def test_methodological_wording_does_not_create_execution_prohibitions(self) -> None:
        for text in (
            "避免批次效应干扰下游分析。",
            "Avoid data leakage in model training.",
            "This cohort has never been analyzed for SPOP mutations.",
        ):
            with self.subTest(text=text):
                self.assertEqual(explicit_execution_constraints(text), ())

    def test_audit_mention_without_prerequisite_keeps_absolute_prohibition(self) -> None:
        self.assertEqual(
            explicit_execution_constraints(
                "Even with a DatasetPassport, do not analyze data."
            ),
            (DATA_ANALYSIS_PROHIBITED,),
        )
        self.assertEqual(
            explicit_execution_constraints(
                "数据审计目前已完成，也严禁下载前列腺癌公共数据。"
            ),
            (DATA_DOWNLOAD_PROHIBITED,),
        )

    def test_continuation_does_not_silently_drop_a_prohibited_action(self) -> None:
        self.assertEqual(
            explicit_execution_constraints(
                "不得下载 TCGA 数据，并对其进行生存分析。"
            ),
            (DATA_DOWNLOAD_PROHIBITED, DATA_ANALYSIS_PROHIBITED),
        )

    def test_capability_scope_distinguishes_cohort_data_from_literature(self) -> None:
        cohort = capability_execution_scope(
            capability_class="survival_analysis",
            network_required=True,
            resource_ids=("cbioportal.prad_tcga_pan_can_atlas_2018",),
        )
        self.assertTrue(cohort.is_data_analysis)
        self.assertTrue(cohort.requires_data_download)
        self.assertTrue(cohort.uses_registered_dataset)
        literature = capability_execution_scope(
            capability_class="evidence_search",
            network_required=True,
            resource_ids=("ncbi.pubmed",),
        )
        self.assertFalse(literature.is_data_analysis)
        self.assertFalse(literature.requires_data_download)
        self.assertFalse(literature.uses_registered_dataset)
        discovery = capability_execution_scope(
            capability_class="dataset_discovery",
            network_required=True,
            resource_ids=("geo.gse_example",),
        )
        self.assertTrue(discovery.is_data_analysis)
        self.assertTrue(discovery.requires_data_download)
        self.assertTrue(discovery.uses_registered_dataset)
        missing_provenance = capability_execution_scope(
            capability_class="survival_result_verification",
            network_required=False,
            resource_ids=(),
        )
        self.assertTrue(missing_provenance.is_data_analysis)
        self.assertFalse(missing_provenance.requires_data_download)
        self.assertTrue(missing_provenance.uses_registered_dataset)

    def test_runtime_blockers_preserve_intent_order_and_dataset_scope(self) -> None:
        constraints = (
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
        )
        self.assertEqual(
            blocking_execution_constraints(
                constraints,
                is_data_analysis=True,
                requires_download=True,
                uses_registered_dataset=True,
            ),
            constraints,
        )
        self.assertEqual(
            blocking_execution_constraints(
                constraints,
                is_data_analysis=True,
                requires_download=False,
                uses_registered_dataset=False,
            ),
            (),
        )
        self.assertTrue(requires_dataset_passport_verification(constraints))
        self.assertFalse(
            requires_dataset_passport_verification((DATA_ANALYSIS_PROHIBITED,))
        )

    def test_registered_public_dataset_is_blocked_without_researcher_wording(
        self,
    ) -> None:
        self.assertEqual(
            blocking_execution_constraints(
                (),
                is_data_analysis=True,
                requires_download=True,
                uses_registered_dataset=True,
            ),
            (
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            ),
        )
        self.assertEqual(
            blocking_execution_constraints(
                (),
                is_data_analysis=False,
                requires_download=False,
                uses_registered_dataset=False,
            ),
            (),
        )
