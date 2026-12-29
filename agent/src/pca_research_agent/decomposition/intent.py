"""Research-intent extraction with a structured-model contract and local fallback."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Protocol

from pca_research_agent.decomposition.execution_constraints import (
    explicit_execution_constraints,
    missing_explicit_execution_constraints,
)
from pca_research_agent.decomposition.models import (
    ContextValue,
    CriticalAmbiguity,
    DecompositionSource,
    InformationStatus,
    ProstateCancerContext,
    ResearchIntent,
    ResearchSubject,
)
from pca_research_agent.decomposition.question_types import QUESTION_TYPES
from pca_research_agent.dispatcher.models import DispatchDecision, DispatchRequest


class IntentExtractionError(ValueError):
    """Raised when a model returns an invalid research intent."""


class ResearchIntentExtractor(Protocol):
    def extract(
        self,
        request: DispatchRequest,
        normalized_text: str,
        dispatch: DispatchDecision,
    ) -> ResearchIntent:
        """Return a structured interpretation without answering the question."""


class StructuredIntentClient(Protocol):
    def extract_research_intent(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return a structured ResearchIntent candidate."""


_CONTEXT_FIELDS = (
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


class StructuredResearchIntentExtractor:
    """Validate provider-neutral structured model output."""

    def __init__(self, client: StructuredIntentClient) -> None:
        self._client = client

    def extract(
        self,
        request: DispatchRequest,
        normalized_text: str,
        dispatch: DispatchDecision,
    ) -> ResearchIntent:
        required_execution_constraints = explicit_execution_constraints(request.raw_text)
        payload = self._client.extract_research_intent(
            {
                "raw_text": request.raw_text,
                "normalized_text": normalized_text,
                "input_mode": request.input_mode.value,
                "task_mode": dispatch.request_kind.value,
                "default_disease": "prostate_cancer",
                "rules": {
                    "unknown_is_not_false": True,
                    "do_not_answer_question": True,
                    "preserve_disease_stage_and_endpoint_distinctions": True,
                    "required_execution_constraints": list(required_execution_constraints),
                },
            }
        )
        if not isinstance(payload, Mapping):
            raise IntentExtractionError("Research intent output must be an object")

        subjects_raw = payload.get("subjects", ())
        if not _is_sequence(subjects_raw):
            raise IntentExtractionError("subjects must be a list")
        subjects = tuple(_parse_subject(item) for item in subjects_raw)

        question_types = _string_tuple(payload.get("question_types"), "question_types")
        unknown = set(question_types) - set(QUESTION_TYPES)
        if unknown:
            raise IntentExtractionError(f"question_types contains unsupported values; allowed values: {sorted(QUESTION_TYPES)}")
        context_raw = payload.get("context")
        if not isinstance(context_raw, Mapping):
            raise IntentExtractionError("context must be an object")
        context = _parse_context(context_raw)

        ambiguities_raw = payload.get("critical_ambiguities", ())
        if not _is_sequence(ambiguities_raw):
            raise IntentExtractionError("critical_ambiguities must be a list")
        ambiguities = tuple(_parse_ambiguity(item) for item in ambiguities_raw)

        try:
            confidence = float(payload["confidence"])
        except (KeyError, TypeError, ValueError) as error:
            raise IntentExtractionError("confidence is required and must be convertible to a number between 0 and 1") from error

        constraints = _string_tuple(payload.get("constraints", ()), "constraints", allow_empty=True)
        missing_constraints = missing_explicit_execution_constraints(
            request.raw_text,
            constraints,
        )
        if missing_constraints:
            raise IntentExtractionError(
                "Research intent omitted explicit execution constraints: "
                f"{list(missing_constraints)}"
            )

        return ResearchIntent(
            schema_version="1.0.0",
            intent_id=_stable_id("intent", normalized_text),
            raw_text=request.raw_text,
            normalized_text=normalized_text,
            language=str(payload.get("language", _detect_language(normalized_text))),
            source=DecompositionSource.STRUCTURED_MODEL,
            confidence=confidence,
            task_mode=dispatch.request_kind.value,
            subjects=subjects,
            question_types=question_types,
            context=context,
            desired_outputs=_string_tuple(
                payload.get("desired_outputs", ()), "desired_outputs", allow_empty=True
            ),
            constraints=constraints,
            critical_ambiguities=ambiguities,
            notes=_string_tuple(payload.get("notes", ()), "notes", allow_empty=True),
        )


class HeuristicResearchIntentExtractor:
    """Transparent development fallback.

    It extracts only explicit terms and product-level defaults. It is not a
    substitute for the structured LLM and always lowers confidence.
    """

    _EXCLUDED_UPPERCASE: ClassVar[set[str]] = {
        "ADT",
        "ARPI",
        "ARSI",
        "BCR",
        "CLI",
        "DNA",
        "GEO",
        "MCP",
        "MFS",
        "MRI",
        "NEPC",
        "OS",
        "PCSS",
        "PFS",
        "PSA",
        "RNA",
        "TCGA",
        "TME",
        "UMAP",
    }

    def extract(
        self,
        request: DispatchRequest,
        normalized_text: str,
        dispatch: DispatchDecision,
    ) -> ResearchIntent:
        subjects = self._extract_subjects(normalized_text)
        question_types = self._extract_question_types(normalized_text)
        context = self._extract_context(normalized_text)
        ambiguities = self._critical_ambiguities(
            normalized_text,
            subjects,
            question_types,
            context,
            dispatch,
        )
        notes = (
            "Development fallback used; semantic interpretation requires model review.",
            "Entity names are not normalized against an external authority in this stage.",
        )
        return ResearchIntent(
            schema_version="1.0.0",
            intent_id=_stable_id("intent", normalized_text),
            raw_text=request.raw_text,
            normalized_text=normalized_text,
            language=_detect_language(normalized_text),
            source=DecompositionSource.PLAYBOOK_FALLBACK,
            confidence=0.55,
            task_mode=dispatch.request_kind.value,
            subjects=subjects,
            question_types=question_types,
            context=context,
            desired_outputs=self._extract_outputs(normalized_text),
            constraints=explicit_execution_constraints(request.raw_text),
            critical_ambiguities=ambiguities,
            notes=notes,
        )

    def _extract_subjects(self, text: str) -> tuple[ResearchSubject, ...]:
        subjects: list[ResearchSubject] = []

        def add(name: str, subject_type: str, normalized: str | None = None) -> None:
            key = (name.casefold(), subject_type)
            if any((item.input_name.casefold(), item.subject_type) == key for item in subjects):
                return
            subjects.append(
                ResearchSubject(
                    input_name=name,
                    subject_type=subject_type,
                    normalized_name=normalized or name,
                )
            )

        if re.search(r"\bNEPC\b|神经内分泌前列腺癌", text, re.IGNORECASE):
            add("NEPC", "disease_entity", "neuroendocrine_prostate_cancer")

        for match in re.finditer(
            r"(?:(?<!多)基因|蛋白|\bgene\b|\bprotein\b)\s*(?:是|为|:|：)?\s*"
            r"([A-Za-z][A-Za-z0-9-]{1,20})",
            text,
            re.IGNORECASE,
        ):
            symbol = match.group(1)
            add(symbol, "gene_or_protein", symbol.upper())

        pathway_match = re.search(
            r"([A-Za-z][A-Za-z0-9_-]{1,20}\s*通路|"
            r"[A-Za-z][A-Za-z0-9 /_-]{1,32}\s+pathway|"
            r"[\u4e00-\u9fff]{2,20}通路)",
            text,
            re.IGNORECASE,
        )
        pathway_text = pathway_match.group(1) if pathway_match else ""
        if pathway_match:
            add(pathway_text.strip(), "pathway")

        for token in re.findall(r"\b[A-Z][A-Z0-9-]{1,14}\b", text):
            if token not in self._EXCLUDED_UPPERCASE and token not in pathway_text:
                add(token, "gene_or_protein", token)

        if re.search(r"多基因|基因集|gene set|signature", text, re.IGNORECASE):
            add("stated gene set or signature", "gene_set")
        if re.search(r"微环境|\bTME\b|免疫浸润|cell state|细胞状态", text, re.IGNORECASE):
            add("tumor microenvironment or cell state", "cell_state")
        if re.search(r"治疗|耐药|resistance|therapy|treatment", text, re.IGNORECASE):
            add("treatment or resistance process", "treatment")
        for dataset_name in re.findall(
            r"\b(?:TCGA|GEO|cBioPortal)\b",
            text,
            re.IGNORECASE,
        ):
            add(dataset_name, "cohort", dataset_name)

        if not subjects:
            add(text, "open_concept")
        return tuple(subjects)

    @staticmethod
    def _extract_question_types(text: str) -> tuple[str, ...]:
        patterns = (
            (
                "cross_species_translation",
                (
                    r"跨物种|人鼠|human\s*[-–—/]\s*mouse|"
                    r"mouse\s*[-–—/]\s*human|human translation"
                ),
            ),
            ("characteristics", r"特征|characteristic|phenotype"),
            ("mechanism", r"机制|调控|相互作用|mechanism|regulat|interaction"),
            ("prognosis", r"预后|生存|prognos|survival"),
            ("biomarker", r"标志物|biomarker|predict|预测"),
            (
                "treatment_resistance",
                (
                    r"耐药|治疗反应|药物反应|疗效|resistance|"
                    r"treatment[- ]response|therapy[- ]response|drug[- ]response"
                ),
            ),
            ("expression", r"表达|expression"),
            (
                "genomic",
                (
                    r"突变|拷贝数|基因组|互斥|共现|mutation|genomic|copy number|"
                    r"mutual(?:ly)? exclusive|co-?occurr"
                ),
            ),
            ("cell_state", r"单细胞|细胞状态|微环境|single[- ]cell|cell state|\bTME\b"),
            ("evidence_landscape", r"文献|证据|研究现状|前沿|literature|evidence"),
            ("analysis", r"分析|TCGA|GEO|cBioPortal|画图|analysis"),
            ("open_research_question", r"知识缺口|开放问题|研究方向|hypothesis|research gap"),
        )
        result = tuple(
            name for name, pattern in patterns if re.search(pattern, text, re.IGNORECASE)
        )
        return result or ("open_research_question",)

    @staticmethod
    def _extract_context(text: str) -> ProstateCancerContext:
        disease_explicit = re.search(
            r"前列腺癌|prostate cancer|\bPCa\b",
            text,
            re.IGNORECASE,
        )
        disease = ContextValue(
            values=("prostate_cancer",),
            status=(InformationStatus.EXPLICIT if disease_explicit else InformationStatus.INFERRED),
            evidence=(disease_explicit.group(0),) if disease_explicit else ("product_default",),
        )
        return ProstateCancerContext(
            disease=disease,
            disease_stage=_matched_context(
                text,
                (
                    ("localized", r"局限性|localized"),
                    ("biochemical_recurrence", r"生化复发|\bBCR\b"),
                    ("mHSPC", r"\bmHSPC\b|转移性激素敏感"),
                    ("mCRPC", r"\bmCRPC\b|转移性去势抵抗"),
                    ("advanced_unspecified", r"晚期|advanced"),
                ),
            ),
            subtype=_matched_context(
                text,
                (
                    ("NEPC", r"\bNEPC\b|神经内分泌前列腺癌"),
                    ("adenocarcinoma", r"前列腺腺癌|腺泡腺癌|adenocarcinoma"),
                ),
            ),
            specimen_site=_matched_context(
                text,
                (
                    ("primary_tumor", r"原发灶|原发肿瘤|primary tumor"),
                    ("metastasis", r"转移灶|metastatic lesion|metastasis"),
                    ("bone_metastasis", r"骨转移|bone metast"),
                    ("blood_or_liquid_biopsy", r"血液|液体活检|liquid biopsy|blood"),
                ),
            ),
            treatment_context=_matched_context(
                text,
                (
                    ("treatment_naive", r"未经治疗|治疗前|treatment[- ]naive|pre[- ]treatment"),
                    ("post_treatment", r"治疗后|post[- ]treatment"),
                    ("resistant", r"耐药|resistan"),
                    ("ADT", r"\bADT\b|雄激素剥夺"),
                    ("ARPI_or_ARSI", r"\bARPI\b|\bARSI\b|雄激素受体通路抑制"),
                    ("taxane", r"紫杉烷|taxane|docetaxel|cabazitaxel"),
                    ("PARP_inhibitor", r"PARP.?抑制剂|PARP inhibitor"),
                ),
            ),
            species_model=_matched_context(
                text,
                (
                    ("human", r"人体|人类|患者|human"),
                    ("mouse", r"小鼠|mouse|murine"),
                    ("cell_line", r"细胞系|cell line"),
                    ("organoid", r"类器官|organoid"),
                    ("xenograft", r"异种移植|xenograft|PDX"),
                ),
            ),
            comparator=_extract_comparator(text),
            clinical_endpoint=_matched_context(
                text,
                (
                    ("BCR", r"生化复发|\bBCR\b"),
                    ("PFS", r"无进展生存|\bPFS\b"),
                    ("MFS", r"无转移生存|\bMFS\b"),
                    ("PCSS", r"前列腺癌特异生存|\bPCSS\b"),
                    ("OS", r"总生存|\bOS\b|overall survival"),
                ),
            ),
            time_origin=_matched_context(
                text,
                (
                    ("diagnosis", r"从诊断|自诊断|from diagnosis"),
                    ("surgery", r"术后|前列腺切除后|after surgery"),
                    ("treatment_start", r"治疗开始|from treatment"),
                ),
            ),
            analysis_unit=_matched_context(
                text,
                (
                    ("patient", r"患者层面|每位患者|patient[- ]level"),
                    ("sample", r"样本层面|sample[- ]level"),
                    ("lesion", r"病灶层面|lesion[- ]level"),
                    ("cell", r"细胞层面|单细胞|single[- ]cell|cell[- ]level"),
                ),
            ),
            data_modality=_matched_context(
                text,
                (
                    ("bulk_transcriptomics", r"bulk|转录组|RNA[- ]seq"),
                    ("single_cell", r"单细胞|single[- ]cell|scRNA"),
                    ("spatial", r"空间组学|空间转录组|spatial"),
                    ("genomics", r"基因组|突变|拷贝数|genomic"),
                    ("proteomics", r"蛋白组|proteom"),
                    ("epigenomics", r"表观遗传|epigen"),
                ),
            ),
            biological_compartment=_matched_context(
                text,
                (
                    ("tumor_microenvironment", r"肿瘤微环境|免疫浸润|\bTME\b"),
                    ("tumor_intrinsic", r"肿瘤内在|肿瘤细胞本身|tumor[- ]intrinsic"),
                ),
            ),
        )

    @staticmethod
    def _extract_outputs(text: str) -> tuple[str, ...]:
        outputs = (
            ("literature_synthesis", r"文献|literature"),
            ("dataset_recommendations", r"数据|队列|dataset|cohort"),
            ("analysis_results", r"分析|analysis"),
            ("figures", r"图|figure|plot"),
            ("research_report", r"报告|report"),
            ("testable_hypotheses", r"假设|hypoth"),
        )
        return tuple(name for name, pattern in outputs if re.search(pattern, text, re.IGNORECASE))

    @staticmethod
    def _critical_ambiguities(
        text: str,
        subjects: tuple[ResearchSubject, ...],
        question_types: tuple[str, ...],
        context: ProstateCancerContext,
        dispatch: DispatchDecision,
    ) -> tuple[CriticalAmbiguity, ...]:
        ambiguities: list[CriticalAmbiguity] = []
        if {"prognosis", "biomarker"} & set(
            question_types
        ) and context.clinical_endpoint.status is InformationStatus.UNRESOLVED:
            ambiguities.append(
                CriticalAmbiguity(
                    field="clinical_endpoint",
                    reason="“预后/预测”会随 BCR、PFS、MFS、PCSS 或 OS 改变研究含义。",
                    question="您希望评价哪个临床终点，以及从哪个时间点开始计算？",
                )
            )
        if (
            context.disease_stage.values == ("advanced_unspecified",)
            and "analysis" in question_types
        ):
            ambiguities.append(
                CriticalAmbiguity(
                    field="disease_stage",
                    reason="“晚期前列腺癌”不足以决定适用队列和比较组。",
                    question="这里的晚期疾病具体指 mHSPC、mCRPC、NEPC，还是需要分别研究？",
                )
            )
        if (
            "analysis" in question_types
            and re.search(r"免疫基因|immune gene", text, re.IGNORECASE)
            and context.biological_compartment.status is InformationStatus.UNRESOLVED
        ):
            ambiguities.append(
                CriticalAmbiguity(
                    field="biological_compartment",
                    reason="整体微环境与肿瘤内在表达需要不同的 purity 处理。",
                    question="您要研究整体肿瘤微环境，还是控制 purity 后的肿瘤细胞内在表达？",
                )
            )
        if any(item.subject_type == "open_concept" for item in subjects) and re.search(
            r"这个|这些|this|these", text, re.IGNORECASE
        ):
            ambiguities.append(
                CriticalAmbiguity(
                    field="research_subject",
                    reason="当前输入引用了对话外的对象，CLI 无法核实具体研究对象。",
                    question="请提供这里所指的具体基因、基因集、通路或科研问题。",
                )
            )
        if dispatch.request_kind.value == "AMBIGUOUS":
            ambiguities.append(
                CriticalAmbiguity(
                    field="research_goal",
                    reason="当前输入没有足够信息判断科研目标。",
                    question="您希望得到背景解释、证据综述、分析计划，还是完整研究报告？",
                )
            )
        return tuple(_dedupe_ambiguities(ambiguities))


def _matched_context(
    text: str,
    patterns: tuple[tuple[str, str], ...],
) -> ContextValue:
    values: list[str] = []
    evidence: list[str] = []
    for value, pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match and value not in values:
            values.append(value)
            evidence.append(match.group(0))
    if not values:
        return ContextValue()
    return ContextValue(
        values=tuple(values),
        status=InformationStatus.EXPLICIT,
        evidence=tuple(evidence),
    )


def _extract_comparator(text: str) -> ContextValue:
    match = re.search(
        r"([^，。；;?？]{1,40})\s*(?:与|和|相比|versus|\bvs\.?\b)\s*"
        r"([^，。；;?？]{1,40})",
        text,
        re.IGNORECASE,
    )
    if not match:
        return ContextValue()
    value = f"{match.group(1).strip()} vs {match.group(2).strip()}"
    return ContextValue(
        values=(value,),
        status=InformationStatus.EXPLICIT,
        evidence=(match.group(0),),
    )


def _parse_subject(value: Any) -> ResearchSubject:
    if not isinstance(value, Mapping):
        raise IntentExtractionError("Each subject must be an object")
    try:
        return ResearchSubject(
            input_name=str(value["input_name"]),
            subject_type=str(value["subject_type"]),
            normalized_name=str(value.get("normalized_name", value["input_name"])),
            identity_status=str(value.get("identity_status", "UNVERIFIED")),
        )
    except KeyError as error:
        raise IntentExtractionError(f"Subject missing keys: {sorted({'input_name', 'subject_type'} - set(value))}; "
            "required keys: ['input_name', 'subject_type']") from error


def _parse_context(value: Mapping[str, Any]) -> ProstateCancerContext:
    unexpected = set(value) - set(_CONTEXT_FIELDS)
    if unexpected:
        raise IntentExtractionError(f"Unexpected context keys: {sorted(unexpected)}; "
            f"allowed keys: {sorted(_CONTEXT_FIELDS)}")
    fields = {name: _parse_context_value(value.get(name), name) for name in _CONTEXT_FIELDS}
    return ProstateCancerContext(**fields)


def _parse_context_value(value: Any, field_name: str) -> ContextValue:
    if not isinstance(value, Mapping):
        raise IntentExtractionError(f"context.{field_name} must be an object")
    try:
        status = InformationStatus(str(value["status"]))
    except (KeyError, ValueError) as error:
        raise IntentExtractionError(f"context.{field_name}.status is required; allowed values: "
            f"{[status.value for status in InformationStatus]}") from error
    values = _string_tuple(
        value.get("values", ()), f"context.{field_name}.values", allow_empty=True
    )
    evidence = _string_tuple(
        value.get("evidence", ()), f"context.{field_name}.evidence", allow_empty=True
    )
    try:
        return ContextValue(values=values, status=status, evidence=evidence)
    except ValueError as error:
        raise IntentExtractionError(f"context.{field_name}: {error}") from error


def _parse_ambiguity(value: Any) -> CriticalAmbiguity:
    if not isinstance(value, Mapping):
        raise IntentExtractionError("Each critical ambiguity must be an object")
    try:
        return CriticalAmbiguity(
            field=str(value["field"]),
            reason=str(value["reason"]),
            question=str(value["question"]),
        )
    except KeyError as error:
        raise IntentExtractionError(f"Critical ambiguity missing keys: {sorted({'field', 'reason', 'question'} - set(value))}; "
            "required keys: ['field', 'question', 'reason']") from error


def _string_tuple(value: Any, field_name: str, allow_empty: bool = False) -> tuple[str, ...]:
    if value is None:
        if allow_empty:
            return ()
        raise IntentExtractionError(f"{field_name} is required")
    if isinstance(value, str):
        result = (value,)
    elif _is_sequence(value):
        result = tuple(str(item) for item in value)
    else:
        raise IntentExtractionError(f"{field_name} must be a string or list of strings")
    if any(not item.strip() for item in result):
        raise IntentExtractionError(f"{field_name} contains an empty value")
    if not allow_empty and not result:
        raise IntentExtractionError(f"{field_name} must not be empty")
    return result


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _detect_language(text: str) -> str:
    return "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"


def _stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _dedupe_ambiguities(
    ambiguities: list[CriticalAmbiguity],
) -> list[CriticalAmbiguity]:
    result: list[CriticalAmbiguity] = []
    seen: set[str] = set()
    for item in ambiguities:
        if item.field not in seen:
            result.append(item)
            seen.add(item.field)
    return result
