"""Deterministic validation for candidate research-question graphs."""

from __future__ import annotations

from pca_research_agent.decomposition.models import (
    DecompositionSource,
    InformationStatus,
    ResearchIntent,
    ResearchQuestionNode,
    ValidationResult,
    ValidationSeverity,
)


class QuestionGraphValidator:
    def validate(
        self,
        intent: ResearchIntent,
        nodes: tuple[ResearchQuestionNode, ...],
        source: DecompositionSource,
    ) -> tuple[ValidationResult, ...]:
        results: list[ValidationResult] = []
        if not nodes:
            return (
                ValidationResult(
                    code="NO_QUESTION_NODES",
                    severity=ValidationSeverity.ERROR,
                    message="No scientific question nodes were generated.",
                ),
            )

        node_ids = [node.node_id for node in nodes]
        if len(node_ids) != len(set(node_ids)):
            results.append(
                ValidationResult(
                    code="DUPLICATE_NODE_ID",
                    severity=ValidationSeverity.ERROR,
                    message="Question graph contains duplicate node identifiers.",
                )
            )

        known = set(node_ids)
        for node in nodes:
            for dependency in node.dependencies:
                if dependency not in known:
                    results.append(
                        ValidationResult(
                            code="UNKNOWN_DEPENDENCY",
                            severity=ValidationSeverity.ERROR,
                            message=f"Node depends on unknown node {dependency}.",
                            node_id=node.node_id,
                        )
                    )
            if not node.evidence_needs:
                results.append(
                    ValidationResult(
                        code="MISSING_EVIDENCE_NEEDS",
                        severity=ValidationSeverity.ERROR,
                        message="Node does not declare required evidence.",
                        node_id=node.node_id,
                    )
                )
            if not node.stop_conditions:
                results.append(
                    ValidationResult(
                        code="MISSING_STOP_CONDITION",
                        severity=ValidationSeverity.ERROR,
                        message="Node has no stopping condition.",
                        node_id=node.node_id,
                    )
                )
            if not node.allowed_claim_level:
                results.append(
                    ValidationResult(
                        code="MISSING_CLAIM_BOUNDARY",
                        severity=ValidationSeverity.ERROR,
                        message="Node has no claim-strength boundary.",
                        node_id=node.node_id,
                    )
                )

        if _contains_cycle(nodes):
            results.append(
                ValidationResult(
                    code="CYCLIC_DEPENDENCY",
                    severity=ValidationSeverity.ERROR,
                    message="Question graph dependencies must be acyclic.",
                )
            )

        for ambiguity in intent.critical_ambiguities:
            results.append(
                ValidationResult(
                    code=f"CRITICAL_AMBIGUITY_{ambiguity.field.upper()}",
                    severity=ValidationSeverity.WARNING,
                    message=ambiguity.reason,
                )
            )

        stages = set(intent.context.disease_stage.values)
        if "localized" in stages and "mCRPC" in stages:
            results.append(
                ValidationResult(
                    code="CROSS_STAGE_BATCH_BIOLOGY_CONFOUNDING",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        "Localized-versus-mCRPC public-cohort comparisons can confound "
                        "study source with disease state; method applicability must be "
                        "checked before capability mapping."
                    ),
                )
            )

        if (
            "NEPC" in intent.context.subtype.values
            and intent.context.treatment_context.status is InformationStatus.UNRESOLVED
        ):
            results.append(
                ValidationResult(
                    code="NEPC_CONTEXT_BRANCH_REQUIRED",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        "The graph must preserve de novo and treatment-emergent NEPC "
                        "as separate branches until evidence supports combining them."
                    ),
                )
            )

        if source is DecompositionSource.PLAYBOOK_FALLBACK:
            results.append(
                ValidationResult(
                    code="MODEL_SCIENTIFIC_REVIEW_REQUIRED",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        "The local fallback produced this candidate graph; a structured "
                        "LLM scientific review is required before capability mapping."
                    ),
                )
            )

        if not any(item.severity is ValidationSeverity.ERROR for item in results):
            results.insert(
                0,
                ValidationResult(
                    code="STRUCTURE_VALID",
                    severity=ValidationSeverity.PASS,
                    message="Question graph passed deterministic structural validation.",
                ),
            )
        return tuple(results)


def _contains_cycle(nodes: tuple[ResearchQuestionNode, ...]) -> bool:
    dependencies = {node.node_id: set(node.dependencies) for node in nodes}
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str) -> bool:
        if node_id in visiting:
            return True
        if node_id in visited:
            return False
        visiting.add(node_id)
        for dependency in dependencies.get(node_id, ()):
            if dependency in dependencies and visit(dependency):
                return True
        visiting.remove(node_id)
        visited.add(node_id)
        return False

    return any(visit(node_id) for node_id in dependencies)
