"""Semantic-classifier interface and a transparent development fallback."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DecisionSource,
    DispatchRequest,
    RequestKind,
    SemanticAssessment,
)


class SemanticClassifier(Protocol):
    """Adapter contract for GPT-5.6 or another structured-output model."""

    def classify(self, request: DispatchRequest, normalized_text: str) -> SemanticAssessment:
        """Return a structured assessment without answering the scientific question."""


class SemanticClassificationError(ValueError):
    """Raised when a semantic model returns an invalid classification."""


class StructuredClassificationClient(Protocol):
    """Provider-neutral client contract for structured model output."""

    def classify_dispatch(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return one structured dispatcher classification."""


class StructuredSemanticClassifier:
    """Validate structured model output before it reaches route policy."""

    def __init__(self, client: StructuredClassificationClient, *, action_aware: bool = False) -> None:
        self._client = client
        self._action_aware = action_aware

    def classify(self, request: DispatchRequest, normalized_text: str) -> SemanticAssessment:
        from pca_research_agent.dispatcher.requested_action import (
            action_dispatch_request,
            validate_action,
        )

        payload = self._client.classify_dispatch(
            action_dispatch_request(request, normalized_text) if self._action_aware else {
                "raw_text": request.raw_text,
                "normalized_text": normalized_text,
                "input_mode": request.input_mode.value,
                "context": request.context.value,
                "default_disease_context": "prostate cancer",
            }
        )
        if not isinstance(payload, Mapping):
            raise SemanticClassificationError("Semantic classifier output must be an object")
        if self._action_aware:
            try:
                payload = {**payload, "request_kind": validate_action(payload, request.raw_text)}
            except ValueError as error:
                raise SemanticClassificationError(str(error)) from error

        try:
            request_kind = RequestKind(str(payload["request_kind"]))
            confidence = float(payload["confidence"])
        except (KeyError, TypeError, ValueError) as error:
            raise SemanticClassificationError(
                "Semantic classifier output has invalid request_kind or confidence"
            ) from error

        if not 0.0 <= confidence <= 1.0:
            raise SemanticClassificationError(
                "Semantic classifier confidence must be between 0 and 1"
            )

        rationale = _string_tuple(payload.get("rationale", ()), "rationale")
        subject_types = _string_tuple(payload.get("subject_types", ()), "subject_types")
        playbooks = _string_tuple(
            payload.get("suggested_playbook_families", ()),
            "suggested_playbook_families",
        )
        return SemanticAssessment(
            request_kind=request_kind,
            confidence=confidence,
            rationale=rationale,
            subject_types=subject_types,
            suggested_playbooks=playbooks,
            source=DecisionSource.SEMANTIC_MODEL,
        )


class RuleBasedSemanticClassifier:
    """Deterministic fallback for development and tests.

    This classifier is not the intended scientific semantic layer. It only routes
    explicit requests while the LLM Adapter is not implemented. Ambiguous inputs
    abstain instead of being forced into a route.
    """

    _PROJECT_CONTROL = re.compile(
        r"(?:继续|项目状态|工作日志|文件夹|目录|git|github|调度器|dispatcher|架构|产品设计)",
        re.IGNORECASE,
    )
    _FULL_RESEARCH = re.compile(
        r"(?:完整|全面|端到端).{0,16}(?:研究|分析|报告)|"
        r"(?:查文献|检索文献).{0,30}(?:数据|分析).{0,30}(?:报告|图)",
        re.IGNORECASE,
    )
    _ANALYSIS = re.compile(
        r"(?:TCGA|GEO|cBioPortal|单细胞|single[- ]cell|空间组学|spatial|"
        r"生存分析|差异分析|富集分析|下载数据|运行分析|画图|作图|队列分析)",
        re.IGNORECASE,
    )
    _BROAD_RESEARCH = re.compile(
        r"(?:有什么特征|研究前沿|证据版图|研究现状|研究方向|知识缺口|"
        r"开放问题|全面评价|系统研究)",
        re.IGNORECASE,
    )
    _EXPERT = re.compile(
        r"(?:机制|相互作用|调控|通路|耐药|预后|表达|突变|拷贝数|"
        r"谱系|细胞状态|微环境|生物标志物|临床结局)",
        re.IGNORECASE,
    )
    _BRIEF = re.compile(
        r"(?:是什么|简单介绍|简要介绍|简单概述|简要概述|科普|基础概念)",
        re.IGNORECASE,
    )

    def classify(self, request: DispatchRequest, normalized_text: str) -> SemanticAssessment:
        if (
            request.context is ConversationContext.PRODUCT_DEVELOPMENT
            and self._PROJECT_CONTROL.search(normalized_text)
        ):
            kind = RequestKind.PROJECT_CONTROL
            reason = "Explicit project-maintenance language was detected."
        elif self._FULL_RESEARCH.search(normalized_text):
            kind = RequestKind.END_TO_END_RESEARCH
            reason = "The input explicitly requests an end-to-end research deliverable."
        elif self._ANALYSIS.search(normalized_text):
            kind = RequestKind.ANALYSIS_TASK
            reason = "The input explicitly names data or an executable analysis."
        elif self._BROAD_RESEARCH.search(normalized_text):
            kind = RequestKind.BROAD_RESEARCH
            reason = "The input asks a broad question that requires scientific decomposition."
        elif self._EXPERT.search(normalized_text):
            kind = RequestKind.EXPERT_KNOWLEDGE
            reason = "The input asks for specialist biological or clinical-research knowledge."
        elif self._BRIEF.search(normalized_text):
            kind = RequestKind.BRIEF_EXPLANATION
            reason = "The input explicitly asks for a short orienting explanation."
        else:
            kind = RequestKind.AMBIGUOUS
            reason = "No explicit route marker was strong enough for the development fallback."

        playbooks, subjects = _suggest_playbooks(normalized_text)
        confidence = 0.0 if kind is RequestKind.AMBIGUOUS else 0.65
        return SemanticAssessment(
            request_kind=kind,
            confidence=confidence,
            rationale=(reason,),
            subject_types=subjects,
            suggested_playbooks=playbooks,
            source=DecisionSource.HEURISTIC_FALLBACK,
        )


def _suggest_playbooks(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    playbooks: list[str] = []
    subjects: list[str] = []

    def add(playbook: str, subject: str) -> None:
        if playbook not in playbooks:
            playbooks.append(playbook)
        if subject not in subjects:
            subjects.append(subject)

    if re.search(r"\bNEPC\b|神经内分泌前列腺癌", text, re.IGNORECASE):
        add("pca.disease_entity.nepc_characteristics", "disease_entity")
    if re.search(r"多基因|基因集|gene set|signature", text, re.IGNORECASE):
        add("pca.multi_gene_or_signature", "gene_set")
    elif re.search(r"基因|蛋白|\bgene\b|\bprotein\b", text, re.IGNORECASE):
        add("pca.single_gene_or_protein", "gene_or_protein")
    if re.search(r"通路|网络|\bpathway\b|\bnetwork\b", text, re.IGNORECASE):
        add("pca.pathway_or_network", "pathway")
    if re.search(r"细胞类型|细胞状态|微环境|单细胞|single[- ]cell", text, re.IGNORECASE):
        add("pca.cell_state_or_microenvironment", "cell_state")
    if re.search(r"治疗|耐药|进展|\btherapy\b|\bresistance\b", text, re.IGNORECASE):
        add("pca.treatment_or_resistance", "treatment")
    if re.search(
        r"标志物|预后|生存|临床结局|biomarker|prognos|survival|endpoint",
        text,
        re.IGNORECASE,
    ):
        if "gene_or_protein" not in subjects and "gene_set" not in subjects:
            subject = "clinical_endpoint"
        else:
            subject = subjects[0]
        add("pca.biomarker_or_outcome", subject)
    if re.search(r"TCGA|GEO|cBioPortal|队列|数据集", text, re.IGNORECASE):
        add("pca.dataset_or_cohort", "cohort")

    if not playbooks:
        add("pca.open_research_question", "open_concept")

    return tuple(playbooks), tuple(subjects)


def _string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise SemanticClassificationError(f"{field_name} must be a string or a list of strings")
    result = tuple(str(item) for item in value)
    if any(not item.strip() for item in result):
        raise SemanticClassificationError(f"{field_name} contains an empty value")
    return result
