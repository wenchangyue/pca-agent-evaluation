"""Deterministic preservation of explicit execution restrictions."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

DATA_DOWNLOAD_PROHIBITED = "DATA_DOWNLOAD_PROHIBITED"
DATA_ANALYSIS_PROHIBITED = "DATA_ANALYSIS_PROHIBITED"
DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD = (
    "DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD"
)
DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS = (
    "DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS"
)

_DIRECT_EXECUTION_ACTION = (
    r"(?:下载|数据下载|获取|分析|数据分析|统计分析|建模|模型训练|外部验证|"
    r"download|fetch\s+(?:data|dataset)|"
    r"access(?:\s+(?:public\s+)?(?:data|dataset|cohort)|\s+or\s+)|"
    r"analy[sz](?:e|ed|ing)?|"
    r"analys(?:is|es)|statistical\s+analysis|model\s+training|"
    r"external\s+validation)"
)
_ENGLISH_EXECUTION_BRIDGE = (
    r"(?:(?:be|perform|run|conduct|execute|carry\s+out)\s+"
    r"(?:(?:a|an|any)\s+)?)?"
)
_NEGATION = re.compile(
    r"严禁|切勿|(?:请)?勿|暂缓|暂停|不要|不得|禁止|不能|不可|不应|不允许|"
    rf"(?:无需|毋须|毋需|避免)(?=\s*{_DIRECT_EXECUTION_ACTION})|"
    rf"不\s*(?:用|必|需要|需|做|搞|进行|执行)\s*(?={_DIRECT_EXECUTION_ACTION})|"
    rf"不(?=\s*{_DIRECT_EXECUTION_ACTION})|"
    rf"(?:do\s+not|don['’]t|must\s+(?:not|never)|mustn['’]t|shall\s+not|"
    rf"should\s+not|shouldn['’]t|may\s+not|cannot|can['’]t|not\s+to)"
    rf"\s*{_ENGLISH_EXECUTION_BRIDGE}(?={_DIRECT_EXECUTION_ACTION})|"
    rf"(?:never|without|avoid|refrain\s+from|hold\s+off(?:\s+on)?)"
    rf"\s*{_ENGLISH_EXECUTION_BRIDGE}(?={_DIRECT_EXECUTION_ACTION})|"
    rf"(?:prohibited\s+from|forbidden\s+from|disallowed\s+from|"
    rf"not\s+permitted\s+to)(?=\s*{_DIRECT_EXECUTION_ACTION})",
    re.IGNORECASE,
)
_CONTRAST = re.compile(r"但是|但|不过|however|\bbut\b", re.IGNORECASE)
_POSITIVE_SCOPE_BREAK = re.compile(
    r"[,，、]\s*(?:只|仅|改为|转而|可以|可|"
    r"only\b|instead\b|then\s+only\b)",
    re.IGNORECASE,
)
_POST_ACTION_PROHIBITION = re.compile(
    r"(?:is|are|be)\s+(?:not\s+permitted|prohibited|forbidden|disallowed)|"
    r"(?:被)?(?:严禁|禁止|不允许|暂缓|暂停)",
    re.IGNORECASE,
)
_AUDIT_TERM = (
    r"(?:数据审计|数据准入|DatasetPassport|dataset\s+passport|"
    r"(?:public\s+)?dataset\s+audit|audit\s+release)"
)
_AUDIT_PREREQUISITE = re.compile(
    rf"{_AUDIT_TERM}\s*(?:之前|前)|"
    rf"{_AUDIT_TERM}.{{0,80}}(?:发布|完成|验证|核验|verified|release)"
    rf"\s*(?:之前|前)|"
    rf"{_AUDIT_TERM}.{{0,80}}(?:未完成|未发布|未验证|pending\b)|"
    rf"(?:before|until|pending|without).{{0,80}}{_AUDIT_TERM}",
    re.IGNORECASE,
)
_DOWNLOAD_ACTION = re.compile(
    r"下载(?:数据|队列)?|数据下载|获取(?:数据|队列)|"
    r"download|fetch\s+(?:data|dataset)|"
    r"access(?:\s+(?:public\s+)?(?:data|dataset|cohort)|\s+or\s+)",
    re.IGNORECASE,
)
_ANALYSIS_ACTION = re.compile(
    r"分析(?:数据|队列)?|数据分析|统计分析|建模|模型训练|外部验证|"
    r"analy[sz](?:e|ed|ing)?|analys(?:is|es)|statistical\s+analysis|model\s+training|"
    r"external\s+validation",
    re.IGNORECASE,
)
_CLAUSE_SPLIT = re.compile(r"[。！？!?；;\n]+|(?<!\d)\.(?=\s|$)")

_CANONICAL_CONSTRAINTS = frozenset(
    {
        DATA_DOWNLOAD_PROHIBITED,
        DATA_ANALYSIS_PROHIBITED,
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    }
)
_DATA_ANALYSIS_CLASSES = frozenset(
    {
        "cross_cohort_validation",
        "dataset_discovery",
        "dataset_identity_validation",
        "cohort_validation",
        "endpoint_validation",
        "external_validation",
        "method_applicability_validation",
        "model_training",
        "single_cell_integration",
        "statistical_validation",
        "survival_result_verification",
    }
)
_BIBLIOGRAPHIC_RESOURCE_IDS = frozenset(
    {
        "ncbi.pubmed",
        "ncbi.pmc_open_access",
    }
)


@dataclass(frozen=True, slots=True)
class CapabilityExecutionScope:
    """Facts needed to apply Intent restrictions to one Capability."""

    is_data_analysis: bool
    requires_data_download: bool
    uses_registered_dataset: bool


def explicit_execution_constraints(text: str) -> tuple[str, ...]:
    """Return canonical restrictions explicitly stated in Chinese or English.

    The detector is deliberately narrow. It only records actions inside the
    scope of an explicit negative phrase and stops that scope at a contrast
    marker such as ``but`` or ``但``.
    """

    constraints: list[str] = []
    for clause in _CLAUSE_SPLIT.split(text):
        for segment in _CONTRAST.split(clause):
            if not segment.strip():
                continue
            audit_bound = bool(_AUDIT_PREREQUISITE.search(segment))
            download_prohibited = _action_is_prohibited(
                segment,
                _DOWNLOAD_ACTION,
            )
            analysis_prohibited = _action_is_prohibited(
                segment,
                _ANALYSIS_ACTION,
            )
            if download_prohibited:
                constraints.append(
                    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD
                    if audit_bound
                    else DATA_DOWNLOAD_PROHIBITED
                )
            if analysis_prohibited:
                constraints.append(
                    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS
                    if audit_bound
                    else DATA_ANALYSIS_PROHIBITED
                )
    return tuple(dict.fromkeys(constraints))


def normalize_execution_constraints(constraints: Iterable[str]) -> tuple[str, ...]:
    """Preserve provider prose and append any canonical restriction it states."""

    normalized: list[str] = []
    for value in constraints:
        item = value.strip()
        if not item:
            continue
        normalized.append(item)
        normalized.extend(explicit_execution_constraints(item))
    return tuple(dict.fromkeys(normalized))


def canonical_execution_constraints(constraints: Iterable[str]) -> tuple[str, ...]:
    """Return only recognized canonical restriction tokens, in source order."""

    canonical: list[str] = []
    for item in normalize_execution_constraints(constraints):
        if item in _CANONICAL_CONSTRAINTS:
            canonical.append(item)
    return tuple(dict.fromkeys(canonical))


def missing_explicit_execution_constraints(
    text: str,
    constraints: Iterable[str],
) -> tuple[str, ...]:
    """Return deterministic restrictions omitted from a candidate Intent."""

    observed = set(canonical_execution_constraints(constraints))
    return tuple(
        item for item in explicit_execution_constraints(text) if item not in observed
    )


def blocking_execution_constraints(
    constraints: Iterable[str],
    *,
    is_data_analysis: bool,
    requires_download: bool,
    uses_registered_dataset: bool,
) -> tuple[str, ...]:
    """Return all restrictions that block one executable workflow.

    Explicit researcher prohibitions remain controlling. Independently of the
    wording of the request, every registered public-dataset workflow also
    inherits the DatasetPassport prerequisites while the external audit
    integration is unavailable. This product invariant must not depend on a
    researcher remembering to state the restriction in free text.
    """

    observed = canonical_execution_constraints(constraints)
    blocked: list[str] = []
    for constraint in observed:
        is_blocked = (
            constraint == DATA_ANALYSIS_PROHIBITED and is_data_analysis
        ) or (
            constraint == DATA_DOWNLOAD_PROHIBITED and requires_download
        ) or (
            constraint == DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS
            and uses_registered_dataset
        ) or (
            constraint == DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD
            and requires_download
            and uses_registered_dataset
        )
        if is_blocked:
            blocked.append(constraint)
    if uses_registered_dataset:
        if requires_download:
            blocked.append(
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD
            )
        if is_data_analysis:
            blocked.append(
                DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS
            )
    return tuple(dict.fromkeys(blocked))


def capability_execution_scope(
    *,
    capability_class: str,
    network_required: bool | None,
    resource_ids: Iterable[str],
) -> CapabilityExecutionScope:
    """Classify data execution without treating literature or tools as cohorts."""

    normalized_resource_ids = tuple(
        resource_id.strip() for resource_id in resource_ids if resource_id.strip()
    )
    uses_registered_dataset = any(
        resource_id
        and not resource_id.startswith("pca.")
        and resource_id not in _BIBLIOGRAPHIC_RESOURCE_IDS
        for resource_id in normalized_resource_ids
    )
    is_data_analysis = (
        uses_registered_dataset
        or capability_class.endswith(
            (
                "_analysis",
                "_deconvolution",
                "_integration",
                "_modeling",
                "_scoring",
                "_training",
            )
        )
        or capability_class in _DATA_ANALYSIS_CLASSES
    )
    if is_data_analysis and not normalized_resource_ids:
        uses_registered_dataset = True
    return CapabilityExecutionScope(
        is_data_analysis=is_data_analysis,
        requires_data_download=bool(network_required) and uses_registered_dataset,
        uses_registered_dataset=uses_registered_dataset,
    )


def execution_constraint_block_message(constraints: Iterable[str]) -> str:
    """Explain a block without claiming that a DatasetPassport was inspected."""

    canonical = set(canonical_execution_constraints(constraints))
    absolute = canonical & {
        DATA_DOWNLOAD_PROHIBITED,
        DATA_ANALYSIS_PROHIBITED,
    }
    conditional = canonical & {
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    }
    if absolute and conditional:
        return (
            "ResearchIntent contains an absolute data-execution prohibition and "
            "a separate DatasetPassport condition; the absolute prohibition remains "
            "controlling."
        )
    if absolute:
        return (
            "ResearchIntent explicitly prohibits the selected data download or "
            "analysis; a DatasetPassport would not override this prohibition."
        )
    return (
        "Public-data download or analysis is blocked until the external audit "
        "integration can verify a DatasetPassport."
    )


def requires_dataset_passport_verification(constraints: Iterable[str]) -> bool:
    """Return whether a block depends on the future external audit integration."""

    return bool(
        set(canonical_execution_constraints(constraints))
        & {
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
        }
    )


def _action_is_prohibited(text: str, action: re.Pattern[str]) -> bool:
    for negative in _NEGATION.finditer(text):
        scope = _POSITIVE_SCOPE_BREAK.split(text[negative.end() :], maxsplit=1)[0]
        if action.search(scope):
            return True
    for match in action.finditer(text):
        if _POST_ACTION_PROHIBITION.search(text[match.end() : match.end() + 80]):
            return True
    return False
