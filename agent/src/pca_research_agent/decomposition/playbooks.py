"""Load, validate, and select declarative research-decomposition playbooks."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pca_research_agent.decomposition.models import InformationStatus, ResearchIntent
from pca_research_agent.resources import resource_root

_EXPERIMENTAL_MODEL_PLAYBOOK_ID = "pca.experimental_model_or_cross_species"
_EXPERIMENTAL_MODEL_CLAIM_LEVELS = frozenset(
    {
        "MODEL_IDENTITY_ONLY",
        "MODEL_SPECIFIC_ASSOCIATION_ONLY",
        "MODEL_SPECIFIC_MECHANISM_ONLY",
        "CROSS_MODEL_CONCORDANCE_ONLY",
        "TRANSLATIONAL_HYPOTHESIS_ONLY",
    }
)
_NONHUMAN_MODEL_CONTEXTS = frozenset({"mouse", "cell_line", "organoid", "xenograft"})


class PlaybookRegistryError(ValueError):
    """Raised when the playbook registry is absent or malformed."""


@dataclass(frozen=True, slots=True)
class PlaybookAxis:
    axis_id: str
    dedupe_key: str
    question_templates: Mapping[str, str]
    why_templates: Mapping[str, str]
    priority: int
    question_types: tuple[str, ...]
    evidence_needs: tuple[str, ...]
    candidate_capability_classes: tuple[str, ...]
    pca_context_requirements: tuple[str, ...]
    dependencies: tuple[str, ...]
    dependency_dedupe_keys: tuple[str, ...]
    ambiguity_gates: tuple[str, ...]
    skip_conditions: tuple[str, ...]
    stop_conditions: tuple[str, ...]
    allowed_claim_level: str


@dataclass(frozen=True, slots=True)
class ResearchPlaybook:
    playbook_id: str
    version: str
    status: str
    title: str
    subject_types: tuple[str, ...]
    question_types: tuple[str, ...]
    triggers: tuple[str, ...]
    exclusions: tuple[str, ...]
    axes: tuple[PlaybookAxis, ...]
    global_skip_conditions: tuple[str, ...]
    global_stop_conditions: tuple[str, ...]


class PlaybookRegistry:
    def __init__(self, registry_path: Path | None = None) -> None:
        self._registry_path = registry_path or locate_default_registry()
        self._playbooks = self._load()

    @property
    def registry_path(self) -> Path:
        return self._registry_path

    def get(self, playbook_id: str) -> ResearchPlaybook:
        try:
            return self._playbooks[playbook_id]
        except KeyError as error:
            raise PlaybookRegistryError(f"Unknown playbook: {playbook_id}") from error

    def all(self) -> tuple[ResearchPlaybook, ...]:
        return tuple(self._playbooks[key] for key in sorted(self._playbooks))

    def select(
        self,
        intent: ResearchIntent,
        suggested_ids: Sequence[str] = (),
    ) -> tuple[ResearchPlaybook, ...]:
        selected_ids: list[str] = []
        subject_types = {subject.subject_type for subject in intent.subjects}
        question_types = set(intent.question_types)

        def add(playbook_id: str) -> None:
            if playbook_id in self._playbooks and playbook_id not in selected_ids:
                selected_ids.append(playbook_id)

        has_specific_subject = any(subject_type != "open_concept" for subject_type in subject_types)
        subject_requirements = {
            "pca.single_gene_or_protein": "gene_or_protein",
            "pca.multi_gene_or_signature": "gene_set",
            "pca.pathway_or_network": "pathway",
            "pca.cell_state_or_microenvironment": "cell_state",
            "pca.dataset_or_cohort": "cohort",
        }
        for playbook_id in suggested_ids:
            if playbook_id == "pca.open_research_question" and has_specific_subject:
                continue
            required_subject = subject_requirements.get(playbook_id)
            if required_subject and required_subject not in subject_types:
                continue
            add(playbook_id)

        base_by_subject = {
            "gene_or_protein": "pca.single_gene_or_protein",
            "gene_set": "pca.multi_gene_or_signature",
            "pathway": "pca.pathway_or_network",
            "cell_state": "pca.cell_state_or_microenvironment",
            "cohort": "pca.dataset_or_cohort",
            "open_concept": "pca.open_research_question",
        }
        for subject_type in sorted(subject_types):
            if subject_type in base_by_subject:
                add(base_by_subject[subject_type])

        if "NEPC" in intent.context.subtype.values:
            add("pca.disease_entity.nepc_characteristics")
        if "treatment_resistance" in question_types:
            add("pca.treatment_or_resistance")
        if {"biomarker", "prognosis"} & question_types:
            add("pca.biomarker_or_outcome")
        if "cell_state" in question_types:
            add("pca.cell_state_or_microenvironment")
        if _needs_experimental_model_playbook(intent):
            add(_EXPERIMENTAL_MODEL_PLAYBOOK_ID)

        if not selected_ids:
            fallback_id = "pca.open_research_question"
            if fallback_id not in self._playbooks:
                raise PlaybookRegistryError("Registry has no applicable or fallback playbook")
            add(fallback_id)

        return tuple(self._playbooks[playbook_id] for playbook_id in selected_ids)

    def _load(self) -> dict[str, ResearchPlaybook]:
        if not self._registry_path.is_dir():
            raise PlaybookRegistryError(
                f"Playbook registry directory does not exist: {self._registry_path}"
            )
        files = sorted(self._registry_path.glob("*.json"))
        if not files:
            raise PlaybookRegistryError(
                f"Playbook registry contains no JSON entries: {self._registry_path}"
            )

        result: dict[str, ResearchPlaybook] = {}
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise PlaybookRegistryError(f"Cannot read playbook {path}: {error}") from error
            playbook = _parse_playbook(payload, path)
            if playbook.playbook_id in result:
                raise PlaybookRegistryError(
                    f"Duplicate playbook id {playbook.playbook_id} in {path}"
                )
            result[playbook.playbook_id] = playbook
        known_dedupe_keys = {
            axis.dedupe_key for playbook in result.values() for axis in playbook.axes
        }
        for playbook in result.values():
            for axis in playbook.axes:
                unknown = set(axis.dependency_dedupe_keys) - known_dedupe_keys
                if unknown:
                    raise PlaybookRegistryError(
                        f"Axis {axis.axis_id} has unknown cross-playbook dependency "
                        f"dedupe keys {sorted(unknown)}"
                    )
                if axis.dedupe_key in axis.dependency_dedupe_keys:
                    raise PlaybookRegistryError(
                        f"Axis {axis.axis_id} cannot depend on its own dedupe key"
                    )
        return result


def locate_default_registry() -> Path:
    candidates = [Path.cwd() / "registry" / "research_playbooks"]
    module_path = Path(__file__).resolve()
    candidates.extend(parent / "registry" / "research_playbooks" for parent in module_path.parents)
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.json")):
            return candidate
    candidate = resource_root() / "registry" / "research_playbooks"
    if candidate.is_dir() and any(candidate.glob('*.json')):
        return candidate
    raise PlaybookRegistryError(
        "Cannot locate registry/research_playbooks. "
        "Run inside the project or pass registry_path explicitly."
    )


def _parse_playbook(payload: Any, path: Path) -> ResearchPlaybook:
    if not isinstance(payload, Mapping):
        raise PlaybookRegistryError(f"Playbook must be a JSON object: {path}")
    try:
        playbook_id = _required_string(payload, "id")
        version = _required_string(payload, "version")
        status = _required_string(payload, "status")
        title = _required_string(payload, "title")
        applies_to = payload["applies_to"]
        axes_raw = payload["axes"]
    except KeyError as error:
        raise PlaybookRegistryError(f"Missing required field {error.args[0]} in {path}") from error
    if not isinstance(applies_to, Mapping):
        raise PlaybookRegistryError(f"applies_to must be an object in {path}")
    if not _is_sequence(axes_raw) or not axes_raw:
        raise PlaybookRegistryError(f"axes must be a non-empty list in {path}")

    axes = tuple(_parse_axis(item, path) for item in axes_raw)
    axis_ids = [axis.axis_id for axis in axes]
    if len(axis_ids) != len(set(axis_ids)):
        raise PlaybookRegistryError(f"Duplicate axis id in {path}")
    for axis in axes:
        missing = set(axis.dependencies) - set(axis_ids)
        if missing:
            raise PlaybookRegistryError(
                f"Axis {axis.axis_id} has unknown dependencies {sorted(missing)} in {path}"
            )
    if playbook_id == _EXPERIMENTAL_MODEL_PLAYBOOK_ID:
        invalid_claim_levels = sorted(
            {
                axis.allowed_claim_level
                for axis in axes
                if axis.allowed_claim_level not in _EXPERIMENTAL_MODEL_CLAIM_LEVELS
            }
        )
        if invalid_claim_levels:
            raise PlaybookRegistryError(
                "Experimental-model playbook has claim levels outside the closed "
                f"model-only vocabulary: {invalid_claim_levels} in {path}"
            )

    return ResearchPlaybook(
        playbook_id=playbook_id,
        version=version,
        status=status,
        title=title,
        subject_types=_string_tuple(applies_to.get("subject_types", ()), "subject_types", path),
        question_types=_string_tuple(applies_to.get("question_types", ()), "question_types", path),
        triggers=_string_tuple(payload.get("triggers", ()), "triggers", path),
        exclusions=_string_tuple(payload.get("exclusions", ()), "exclusions", path),
        axes=axes,
        global_skip_conditions=_string_tuple(
            payload.get("global_skip_conditions", ()), "global_skip_conditions", path
        ),
        global_stop_conditions=_string_tuple(
            payload.get("global_stop_conditions", ()), "global_stop_conditions", path
        ),
    )


def _parse_axis(payload: Any, path: Path) -> PlaybookAxis:
    if not isinstance(payload, Mapping):
        raise PlaybookRegistryError(f"Each axis must be an object in {path}")
    try:
        axis_id = _required_string(payload, "id")
        question_templates = _language_map(
            payload["question_templates"], "question_templates", path
        )
        why_templates = _language_map(payload["why_templates"], "why_templates", path)
        priority = int(payload["priority"])
        allowed_claim_level = _required_string(payload, "allowed_claim_level")
    except KeyError as error:
        raise PlaybookRegistryError(
            f"Axis is missing required field {error.args[0]} in {path}"
        ) from error
    if not 1 <= priority <= 100:
        raise PlaybookRegistryError(f"Axis priority must be between 1 and 100 in {path}")
    stop_conditions = _string_tuple(payload.get("stop_conditions", ()), "stop_conditions", path)
    if not stop_conditions:
        raise PlaybookRegistryError(f"Axis {axis_id} has no stop condition in {path}")
    evidence_needs = _string_tuple(payload.get("evidence_needs", ()), "evidence_needs", path)
    if not evidence_needs:
        raise PlaybookRegistryError(f"Axis {axis_id} has no evidence needs in {path}")

    return PlaybookAxis(
        axis_id=axis_id,
        dedupe_key=str(payload.get("dedupe_key", axis_id)),
        question_templates=question_templates,
        why_templates=why_templates,
        priority=priority,
        question_types=_string_tuple(
            payload.get("question_types", ()), "axis.question_types", path
        ),
        evidence_needs=evidence_needs,
        candidate_capability_classes=_string_tuple(
            payload.get("candidate_capability_classes", ()),
            "candidate_capability_classes",
            path,
        ),
        pca_context_requirements=_string_tuple(
            payload.get("pca_context_requirements", ()),
            "pca_context_requirements",
            path,
        ),
        dependencies=_string_tuple(payload.get("dependencies", ()), "dependencies", path),
        dependency_dedupe_keys=_string_tuple(
            payload.get("dependency_dedupe_keys", ()),
            "dependency_dedupe_keys",
            path,
        ),
        ambiguity_gates=_string_tuple(payload.get("ambiguity_gates", ()), "ambiguity_gates", path),
        skip_conditions=_string_tuple(payload.get("skip_conditions", ()), "skip_conditions", path),
        stop_conditions=stop_conditions,
        allowed_claim_level=allowed_claim_level,
    )


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str) or not value.strip():
        raise PlaybookRegistryError(f"{key} must be a non-empty string")
    return value


def _language_map(value: Any, field_name: str, path: Path) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise PlaybookRegistryError(f"{field_name} must be an object in {path}")
    result = {str(key): str(text) for key, text in value.items() if str(text).strip()}
    if "en" not in result or "zh" not in result:
        raise PlaybookRegistryError(f"{field_name} requires zh and en entries in {path}")
    return result


def _string_tuple(value: Any, field_name: str, path: Path) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        result = (value,)
    elif _is_sequence(value):
        result = tuple(str(item) for item in value)
    else:
        raise PlaybookRegistryError(f"{field_name} must be a string or list in {path}")
    if any(not item.strip() for item in result):
        raise PlaybookRegistryError(f"{field_name} contains an empty value in {path}")
    return result


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _needs_experimental_model_playbook(intent: ResearchIntent) -> bool:
    """Route explicit models and functional questions without clinical overreach."""

    model_contexts = set(intent.context.species_model.values)
    if model_contexts & _NONHUMAN_MODEL_CONTEXTS:
        return True

    question_types = set(intent.question_types)
    if "cross_species_translation" in question_types:
        return True

    raw_text = intent.raw_text
    if _is_explicit_human_only(raw_text):
        return False

    functional_question = bool({"mechanism", "treatment_resistance"} & question_types)
    clinical_endpoint_explicit = (
        intent.context.clinical_endpoint.status is InformationStatus.EXPLICIT
        and bool(intent.context.clinical_endpoint.values)
    )
    if clinical_endpoint_explicit and "mechanism" not in question_types:
        return False
    return functional_question


def _is_explicit_human_only(raw_text: str) -> bool:
    return bool(
        re.search(
            r"(?:仅|只|限于|限定于|限制为)[^，。；;]{0,24}(?:人体|人类|患者)|"
            r"(?:不用|不使用|排除)[^，。；;]{0,16}(?:动物|小鼠|模型)|"
            r"(?:human|patient)[- ](?:data|evidence|samples?)\s+only|"
            r"human[- ]only|only[^.,;]{0,20}humans?|"
            r"(?:restrict(?:ed)?|limit(?:ed)?)[^.,;]{0,24}humans?|"
            r"(?:exclude|without|no)\s+(?:animal|mouse|murine)\b",
            raw_text,
            re.IGNORECASE,
        )
    )
