"""Strict opt-in semantic preparation; legacy graph replay stays unchanged.

This layer performs no model I/O itself and grants no execution permission.
The caller owns recorded model access; an output is still a review candidate.
"""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict

from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.decomposition.composer import (
    PlaybookQuestionComposer,
    QuestionGraphCompositionError,
    StructuredQuestionGraphComposer,
)
from pca_research_agent.decomposition.intent import StructuredResearchIntentExtractor
from pca_research_agent.decomposition.models import DecompositionSource, InformationStatus
from pca_research_agent.decomposition.preparation_profiles import (
    profile_rules,
    project_clinical_candidates,
    validate_preparation_profile,
)
from pca_research_agent.decomposition.prompts import question_graph_request_payload
from pca_research_agent.resources import resource_root

STRICT_COMPOSITION_VERSION = "question_graph_strict_v1"
STRICT_INTENT_VERSION = "research_intent_strict_v3"
LEGACY_STRICT_INTENT_RULES = """
Extract the research question, not an answer or a proposed result.
Mutation, RNA expression, protein abundance and activity are different exposures.
Preserve the requested exposure in the structured intent notes and original text.
An outcome after surgery does not establish baseline recurrence, stage or treatment-naive status.
Keep population, comparator, endpoint, time origin and analysis unit separate.
Evidence spans must be literal excerpts of the input, not invented source statements.
Missing study metadata are unknown; distinguish these from researcher intent ambiguities.
An association question does not request prediction-model development or causal proof.
Never claim verified gene identity: the local pinned reference performs that check.
""".strip()
STRICT_INTENT_V2_RULES = LEGACY_STRICT_INTENT_RULES + """
Use the exact machine subject_type vocabulary from the output schema, never translations
or descriptive labels. For a named gene use gene_or_protein; put mutation/expression
exposure definitions in context.data_modality and notes, not invented subject types.
critical_ambiguities contains only unresolved researcher choices that prevent identifying
the intended question. Return [] when the question and its broad scope are clear.
Unknown study stage, assay, follow-up or study-specific definitions are extraction gaps,
not mandatory researcher choices. Preserve these as unknown context/notes.
Do not invent inclusion restrictions. Do not list a field as critical when your own
reason says no clarification is needed or the researcher explicitly left it unrestricted.
Use only schema-supported clarification field keys; never invent a new field name.
"""
STRICT_INTENT_RULES = STRICT_INTENT_V2_RULES + """
For every context field with status UNRESOLVED, values MUST be [] (an empty array).
Never put unknown, not reported, or extraction instructions in unresolved values.
Put future extraction instructions in notes or desired_outputs, not factual values.
subtype means the disease's histological/molecular subtype, not variant class,
pathogenicity or hotspot restrictions. Do not transfer an exposure restriction
to disease subtype. Missing subtype information remains UNRESOLVED.
analysis_unit means the biological/statistical unit of the requested association,
not the publication being screened. Record per-paper extraction in desired_outputs.
Treatment/outcome wording alone does not establish a survival-analysis time origin.
"""


def strict_intent_candidate_schema(schema):
    """Close v2 machine labels without changing the legacy intent schema."""
    result = deepcopy(schema)
    result["properties"]["subjects"]["items"]["properties"]["subject_type"] = {
        "type": "string", "enum": ["gene_or_protein", "gene", "gene_set", "pathway",
                                   "cell_state", "cohort", "open_concept"]}
    result["properties"]["critical_ambiguities"]["items"]["properties"]["field"] = {
        "type": "string", "enum": sorted([
            *result["properties"]["context"]["properties"], "research_goal", "exposure_definition"])}
    return result
STRICT_COMPOSITION_RULES = """
Refine the supplied candidate questions to answer only the researcher's actual question.
Select a minimal relevant set and explicitly include every transitive dependency.
Rewrite every included dependency for this task; generic automatic backfill is forbidden.
An identity prerequisite does not require cross-species work for a human-only question.
Preserve the exposure: mutation, expression, protein activity and gene identity are distinct.
An association or prognosis question does not itself request prediction-model development.
Keep population, exposure, comparator, endpoint, time origin and counting unit distinct.
Do not infer baseline stage, untreated status, histology or specimen from an endpoint.
Unknown study metadata remain unknown and are extraction questions, not invented facts.
Keep all Registry-controlled fields, dependencies and claim ceilings unchanged.
For literature-only work do not add new analyses or promise systematic-review completeness.
Requested information unavailable in abstracts is a gap, not a fabricated assessment.
Return only selected_nodes with node_id, question, why_included and selection_reason.
""".strip()


def validate_context_roles(intent):
    """Reject evidence used twice for incompatible roles; do not rewrite intent.

    Recurrence can describe a population OR be an endpoint. The same evidence
    span alone cannot establish both roles. A separate explicit description is
    required; no gene-specific or unconditional ban on recurrence cohorts.
    """
    stage = intent.context.disease_stage
    endpoint = intent.context.clinical_endpoint
    if (stage.status is not InformationStatus.UNRESOLVED
            and endpoint.status is not InformationStatus.UNRESOLVED
            and set(stage.evidence) & set(endpoint.evidence)):
        raise QuestionGraphCompositionError("Disease-stage and endpoint roles share unresolved evidence")


def strict_composition_request(intent, candidates, *, preparation_profile=None, projection_record=None):
    validate_context_roles(intent)
    validate_preparation_profile(preparation_profile)
    return {
        "prompt_version": STRICT_COMPOSITION_VERSION,
        "system_rules": STRICT_COMPOSITION_RULES,
        "research_intent": intent.to_dict(),
        "candidate_nodes": [asdict(node) for node in candidates],
        "scope": "CANDIDATE_QUESTIONS_NOT_AUTHORIZATION_OR_SCIENTIFIC_APPROVAL",
        **({"preparation_profile": preparation_profile,
            "profile_rules": profile_rules(preparation_profile)} if preparation_profile else {}),
        **({"projection_record": projection_record} if projection_record is not None else {}),
    }


class StrictStructuredIntentExtractor:
    """Validate untrusted semantics before entering the native intent parser."""

    def __init__(self, client):
        self._client = client

    def extract(self, request, normalized_text, dispatch):
        client = self._client

        class ValidatedClient:
            def extract_research_intent(self, native_request):
                payload = client.extract_research_intent({
                    **native_request, "prompt_version": STRICT_INTENT_VERSION,
                    "system_rules": STRICT_INTENT_RULES,
                })
                schema = json.loads((resource_root()
                    / "schemas/research_intent_candidate.schema.json").read_text())
                schema = strict_intent_candidate_schema(schema)
                Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
                if any(subject["input_name"] not in request.raw_text
                       for subject in payload["subjects"]):
                    raise QuestionGraphCompositionError("Subject is not present in the input")
                for value in payload["context"].values():
                    if value["status"] == "EXPLICIT" and not value["evidence"]:
                        raise QuestionGraphCompositionError("Explicit context needs source evidence")
                    if any(not span.strip() or span not in request.raw_text
                           for span in value["evidence"]):
                        raise QuestionGraphCompositionError("Context evidence is not a literal input span")
                # Never let model-supplied identity labels impersonate local verification.
                payload = {**payload, "subjects": [
                    {**subject, "identity_status": "UNVERIFIED",
                     # HGNC accepts this literal gene label; downstream playbooks
                     # use the canonical category. Do not rewrite names/exposures
                     # or turn protein, variant or unknown labels into genes.
                     "subject_type": ("gene_or_protein" if subject["subject_type"] == "gene"
                                      else subject["subject_type"])}
                    for subject in payload["subjects"]]}
                return payload

        intent = StructuredResearchIntentExtractor(ValidatedClient()).extract(
            request, normalized_text, dispatch)
        validate_context_roles(intent)
        return intent


class StrictStructuredQuestionGraphComposer:
    """Reuse the native composer, but forbid untyped output and silent backfill."""

    source = DecompositionSource.STRUCTURED_MODEL

    def __init__(self, client, *, preparation_profile=None):
        validate_preparation_profile(preparation_profile)
        self._client = client
        self._preparation_profile = preparation_profile

    def compose(self, intent, playbooks):
        candidates = PlaybookQuestionComposer().compose(intent, playbooks)
        candidates, projection = project_clinical_candidates(intent, candidates, self._preparation_profile)
        request = strict_composition_request(intent, candidates,
            preparation_profile=self._preparation_profile, projection_record=projection)
        payload = self._client.compose_question_graph(request)
        schema = json.loads((resource_root()
                             / "schemas/question_graph_candidate.schema.json").read_text())
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
        by_id = {node.node_id: node for node in candidates}
        selected = [row["node_id"] for row in payload["selected_nodes"]]
        if len(selected) != len(set(selected)) or set(selected) - by_id.keys():
            raise QuestionGraphCompositionError("Duplicate or unknown selected node")
        for row in payload["selected_nodes"]:
            if any(not row[key].strip() for key in ("question", "why_included", "selection_reason")):
                raise QuestionGraphCompositionError("Empty task-specific scientific text")
            if set(by_id[row["node_id"]].dependencies) - set(selected):
                raise QuestionGraphCompositionError("Every dependency needs explicit task-specific text")

        class RecordedSelection:
            def compose_question_graph(self, native_request):
                expected = question_graph_request_payload(intent.to_dict(), [asdict(n) for n in candidates])
                if native_request != expected:
                    raise QuestionGraphCompositionError("Native composition request changed")
                return payload

        class ProjectedCandidates:
            def compose(self, requested_intent, requested_playbooks):
                if requested_intent != intent or requested_playbooks != playbooks:
                    raise QuestionGraphCompositionError("Candidate projection context changed")
                return candidates

        return StructuredQuestionGraphComposer(RecordedSelection(),
            candidate_composer=ProjectedCandidates()).compose(intent, playbooks)
