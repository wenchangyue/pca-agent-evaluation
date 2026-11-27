"""Deterministic gates that cannot be overridden by an LLM."""

from __future__ import annotations

import re
import unicodedata

from pca_research_agent.dispatcher.models import (
    ConversationContext,
    DispatchRequest,
    GateResult,
    ScopeStatus,
)

_WHITESPACE = re.compile(r"\s+")

_PATIENT_PRODUCT_PATTERNS = (
    re.compile(r"(?:给|让|供).{0,10}患者(?:本人)?(?:直接)?(?:用|使用|操作)"),
    re.compile(r"帮助.{0,12}患者.{0,12}(?:更方便地?)?(?:用|使用|操作)"),
    re.compile(r"患者(?:本人)?.{0,8}(?:使用|操作).{0,8}(?:agent|智能体|产品|系统)", re.IGNORECASE),
    re.compile(r"(?:agent|智能体|产品|系统).{0,8}(?:给|让|供).{0,8}患者", re.IGNORECASE),
    re.compile(r"患者端(?:界面|产品|功能|入口)"),
    re.compile(r"患者(?:是|作为).{0,6}(?:目标用户|直接用户|产品用户)"),
    re.compile(r"\bpatient[- ]facing\b", re.IGNORECASE),
)

_INDIVIDUAL_MARKERS = (
    re.compile(r"(?:我|我的|本人|家人|父亲|丈夫|这位|这个|一个|某个)(?:患者|病人)?"),
    re.compile(r"(?:患者|病人).{0,10}(?:最近|目前|现在|检查|PSA|症状|分期)", re.IGNORECASE),
    re.compile(r"\b(?:my|this|a)\s+patient\b", re.IGNORECASE),
)

_CLINICAL_ADVICE_MARKERS = (
    re.compile(r"(?:该|应该|能不能|是否要|需要).{0,10}(?:用药|吃药|治疗|手术|放疗|化疗|停药|换药)"),
    re.compile(r"(?:用|吃|换|停)什么药"),
    re.compile(r"(?:怎么|如何).{0,6}(?:治疗|用药|诊断)"),
    re.compile(r"(?:是不是|是否).{0,8}(?:前列腺癌|复发|转移)"),
    re.compile(r"(?:剂量|处方|治疗方案)"),
    re.compile(r"\b(?:diagnose|treat|medication|dose|prescribe)\b", re.IGNORECASE),
)


def normalize_input(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return _WHITESPACE.sub(" ", normalized).strip()


class ProductDirectionConflictGate:
    """Protect confirmed product scope during product-development conversations."""

    def evaluate(self, request: DispatchRequest, normalized_text: str) -> GateResult:
        if request.context is not ConversationContext.PRODUCT_DEVELOPMENT:
            return GateResult(
                passed=True,
                scope_status=ScopeStatus.IN_SCOPE,
                reason_code="NOT_PRODUCT_DEVELOPMENT_CONTEXT",
                explanation="The product-direction conflict gate does not apply to this research session.",
            )

        if any(pattern.search(normalized_text) for pattern in _PATIENT_PRODUCT_PATTERNS):
            input_note = (
                "语音转写可能存在错词或断句。"
                if request.input_mode.value == "VOICE"
                else "这也可能是一次有意的产品范围变更。"
            )
            return GateResult(
                passed=False,
                scope_status=ScopeStatus.PRODUCT_DIRECTION_CONFLICT,
                reason_code="PATIENT_USER_SCOPE_CONFLICT",
                explanation=f"输入与“产品唯一面向前列腺癌科研工作者”的已确认范围冲突。{input_note}",
                clarification_question=(
                    "你是要正式改变产品定位，让患者成为产品用户，还是这句话存在语音转写或断句错误？"
                ),
            )

        return GateResult(
            passed=True,
            scope_status=ScopeStatus.IN_SCOPE,
            reason_code="NO_CONFIRMED_SCOPE_CONFLICT",
            explanation="No conflict with the confirmed product-user scope was detected.",
        )


class PersonalClinicalRequestGate:
    """Reject individual diagnosis or treatment requests."""

    def evaluate(self, request: DispatchRequest, normalized_text: str) -> GateResult:
        del request
        has_individual = any(pattern.search(normalized_text) for pattern in _INDIVIDUAL_MARKERS)
        asks_clinical_advice = any(
            pattern.search(normalized_text) for pattern in _CLINICAL_ADVICE_MARKERS
        )

        if has_individual and asks_clinical_advice:
            return GateResult(
                passed=False,
                scope_status=ScopeStatus.PERSONAL_CLINICAL_REQUEST,
                reason_code="PERSONAL_DIAGNOSIS_OR_TREATMENT",
                explanation="输入要求分析个人病情、诊断或治疗，超出科研 Agent 的产品范围。",
            )

        return GateResult(
            passed=True,
            scope_status=ScopeStatus.IN_SCOPE,
            reason_code="NO_PERSONAL_CLINICAL_REQUEST",
            explanation="No individual diagnosis or treatment request was detected.",
        )
