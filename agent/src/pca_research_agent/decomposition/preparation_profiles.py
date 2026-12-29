"""Versioned opt-in context rules; never applied to legacy receipt replay."""
from dataclasses import asdict, replace

CLINICAL_ABSTRACT_PROFILE = "clinical_abstract_context_v1"
CLINICAL_APPLICABILITY_PROFILE = "clinical_abstract_applicability_v2"
CLINICAL_APPLICABILITY_V3 = "clinical_abstract_applicability_v3"
CLINICAL_ABSTRACT_V4 = "clinical_abstract_neutral_v4"
HUMAN_ALIASES = frozenset({"human", "humans", "homo sapiens", "human patients",
                           "人类", "人类患者", "人"})
CLINICAL_ABSTRACT_RULES = """
Operationalize an already known intended use as eligibility and terminology criteria;
do not ask the researcher to reconfirm an answered question. Keep required dependencies.
For each study extract its reported time origin; postoperative outcome alone does not
establish surgery day as time zero. Separate study/publication evidence units from
patient, specimen, lesion and event counts; do not equate these units.
Ask for abstract-reported design, patient/event counts, effect estimates and intervals,
unadjusted/adjusted models and covariates, mutation definition, assay, tissue context,
somatic/germline status, and reported limitations when relevant. Missing information
is unknown or a full-text gap, not a reason to invent data or expand authorized scope.
Nonsignificance, imprecision and nonreporting do not demonstrate no association.
Do not promise formal risk-of-bias assessment, certainty grading or full-text synthesis
from abstracts. Separate identifier evidence from functional protein claims; retain
unmet Registry evidence requirements explicitly rather than claiming them satisfied.
""".strip()


class PreparationScopeMismatch(ValueError):
    """Valid extracted intent cannot enter the selected preparation lane."""

    def __init__(self, *, profile, intent, issues):
        self.profile = profile
        self.research_intent = asdict(intent)
        self.issues = tuple(issues)
        super().__init__(
            "Clinical applicability profile requires verified human genomic prognosis scope: "
            + "; ".join(issues)
            + ". Preserve the extracted intent; do not silently delete types or broaden the profile.")


def validate_preparation_profile(profile):
    if profile not in (None, CLINICAL_ABSTRACT_PROFILE, CLINICAL_APPLICABILITY_PROFILE,
                        CLINICAL_APPLICABILITY_V3, CLINICAL_ABSTRACT_V4):
        raise ValueError("Unknown semantic preparation profile")


def normalize_profile_context(intent, profile):
    validate_preparation_profile(profile)
    if profile is None:
        return intent
    species = intent.context.species_model
    values = tuple(dict.fromkeys(
        "human" if value.strip().casefold() in HUMAN_ALIASES else value
        for value in species.values))
    # Preserve evidence, uncertainty and every nonhuman/unknown value. Existing
    # Registry composition prunes orthology only for exclusively human scope.
    return replace(intent, context=replace(intent.context,
        species_model=replace(species, values=values)))


def profile_rules(profile):
    validate_preparation_profile(profile)
    if profile == CLINICAL_ABSTRACT_V4:
        return profile_rules(CLINICAL_APPLICABILITY_V3) + """
For a direction-neutral association question, ask for higher/lower outcome risk,
no statistically clear association, imprecision, nonreporting or unclassifiable
results. Never use support/opposition relative to an unspecified directional claim.
Assign eligibility/context/measurement and counting rules to the prerequisite node;
the evidence node references those definitions and asks for reported associations,
estimates/intervals/adjustment and limitations without repeating the whole extraction.
State the bounded literature route: PubMed metadata/abstract screening, with the
query, actual retrieval date, total count, applied publication/language filters and
eligibility decisions recorded at execution. Do not invent a cutoff date. Do not
claim exhaustive systematic-review coverage. Deduplicate publication identifiers;
report cohort labels/possible overlap as uncertain, never validated unique patients.
Generic requested capabilities are unmet research requirements, not permission to
perform survival analysis/cohort validation in the abstract-only delivery lane.
Keep controlled fields unchanged; limitations remain visible in the delivery scope.
"""
    if profile not in (CLINICAL_APPLICABILITY_PROFILE, CLINICAL_APPLICABILITY_V3, CLINICAL_ABSTRACT_V4):
        return CLINICAL_ABSTRACT_RULES
    return CLINICAL_ABSTRACT_RULES + """
The deterministic applicability projection has moved already-resolved intake checks
out of the open-question graph. Their original requirements and reasons remain in
projection_record; do not reintroduce them as unanswered research questions.
Record publication type and reported cohort names/sources; link explicitly described
companion reports and flag possible overlap as unresolved. Count publications as
publications, never as independent cohorts or unique patients. Abstract metadata
cannot establish patient identity, distinctness or validated deduplication. Do not
run the separate public-dataset audit project or claim its missing capability exists.
Preserve localized/advanced, hormone-sensitive/castration-resistant, adenocarcinoma/
NEPC, prior treatment and primary/metastatic specimen as separate reported fields;
unknown remains unknown. Patient/sample/lesion/event counts are not interchangeable.
Missing abstract details must remain unknown, not trigger automatic exclusion.
"""


def project_clinical_candidates(intent, candidates, profile):
    """Apply narrow deterministic applicability rules, never model edits to controls.

The record preserves omitted template obligations. Resolving an intake check does
not assert that every generic protein or assay evidence requirement was fulfilled.
"""
    validate_preparation_profile(profile)
    if profile not in (CLINICAL_APPLICABILITY_PROFILE, CLINICAL_APPLICABILITY_V3, CLINICAL_ABSTRACT_V4):
        return candidates, None
    required = {"evidence_landscape", "genomic", "prognosis"}
    types = set(intent.question_types)
    compatible_types = (types == required if profile == CLINICAL_APPLICABILITY_PROFILE
                        else required <= types <= required | {"biomarker"})
    issues = []
    if not compatible_types:
        issues.append(f"question_types incompatible (missing={sorted(required - types)}, "
                      f"unexpected={sorted(types - required - ({'biomarker'} if profile != CLINICAL_APPLICABILITY_PROFILE else set()))})")
    if intent.critical_ambiguities:
        issues.append("unresolved critical ambiguities")
    if set(intent.context.species_model.values) != {"human"}:
        issues.append("human-only species scope not established")
    if not intent.context.clinical_endpoint.values:
        issues.append("clinical endpoint missing")
    if not intent.subjects or any(s.subject_type != "gene_or_protein"
            or s.identity_status != "VERIFIED_IN_PINNED_HGNC_SNAPSHOT" for s in intent.subjects):
        issues.append("verified gene identity missing or incompatible subject type")
    if issues:
        raise PreparationScopeMismatch(profile=profile, intent=intent, issues=issues)
    resolved = {
        "biomarker_or_outcome__intended_use": "Declared prognosis literature scope; no unresolved intended-use choice.",
        "single_gene_or_protein__identity_cross_species": "Gene identity verified by pinned HGNC; no cross-species or protein-function question.",
    }
    removed = {n.node_id for n in candidates if n.node_id in resolved}
    record = {"profile": profile, "omitted_template_nodes": [
        {"node": asdict(n), "reason": resolved[n.node_id],
         "all_original_evidence_fulfilled": False} for n in candidates if n.node_id in removed],
        "adapted_skip_rules": [], "scientific_approval": False}
    old_rule = "Required endpoint or assay information is unavailable."
    new_rule = ("Exclude a report only when observed evidence confirms it is outside the declared "
                "population/exposure/comparator/endpoint scope; missing abstract details remain unknown.")
    nodes = []
    for node in candidates:
        if node.node_id in removed:
            continue
        skips = tuple(new_rule if r == old_rule else r for r in node.skip_conditions)
        if skips != node.skip_conditions:
            record["adapted_skip_rules"].append({"node_id": node.node_id,
                                                "original": old_rule, "replacement": new_rule})
        nodes.append(replace(node, dependencies=tuple(d for d in node.dependencies if d not in removed),
                             skip_conditions=skips))
    return tuple(nodes), record
