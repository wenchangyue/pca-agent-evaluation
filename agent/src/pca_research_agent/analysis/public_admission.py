"""D-259 public admission from pinned upstream assessments and bound file bytes."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from pca_research_agent.analysis.admission_checks import (
    _cohort,
    _identity,
    _measurement,
    _required,
    _tables,
    _unique,
    check_method_unit,
    check_recipe_tables,
    recipe_unit,
)
from pca_research_agent.analysis.local_admission import RUNS_ROOT

PUBLIC_SOURCE = "PUBLIC_RELEASE"
STUDY_ID = "prad_tcga_pan_can_atlas_2018"
DATASET_ID = "cbioportal:" + STUDY_ID
GDC_DATASET_ID = "gdc_biotab:TCGA-PRAD"
GDC_STUDY_ID = "TCGA-PRAD:legacy_clinical_biotab"
CONFIG_PATH = Path(__file__).resolve().parents[3] / "config/upstream_use_assessments.json"
BUNDLED_PATH = Path(__file__).resolve().parents[1] / "dataset_evidence/pins.json"
USES = {"cohort_selection", "genomic_association", "survival_cox"}


@dataclass(frozen=True)
class TrustedAssessment:
    assessment: dict
    samples: tuple[dict, ...]
    evidence_sha256: tuple[str, ...]
    evidence_files: tuple[tuple[str, bytes], ...] = ()
    # Documents whose recorded hash is shipped but whose text is not: checked when the package was built, not on this computer.
    recorded_only: tuple[str, ...] = ()


def pins_path() -> Path:
    """PCA_UPSTREAM_ASSESSMENTS if set, else a checkout's own config, else the evidence shipped with the package."""
    configured = os.environ.get("PCA_UPSTREAM_ASSESSMENTS")
    if configured:
        return Path(configured)
    return CONFIG_PATH if CONFIG_PATH.is_file() else BUNDLED_PATH


def load_pins() -> list[dict]:
    """Pins with paths resolved against their own file. Only the packaged file may name hash-only evidence."""
    path = pins_path()
    bundled = path.resolve() == BUNDLED_PATH.resolve()
    pins = json.loads(path.read_bytes())["assessments"]
    return [{**pin, "path": str(path.parent / pin["path"]),
             "source_metadata_dir": str(path.parent / pin["source_metadata_dir"]),
             "hash_only": pin.get("hash_only", {}) if bundled else {}}
            for pin in (pins if isinstance(pins, list) else [])
            if isinstance(pin, dict) and isinstance(pin.get("path"), str)
            and isinstance(pin.get("source_metadata_dir"), str)]


def trusted_assessment(dataset_id: str, method: str) -> TrustedAssessment:
    """Only code-configured pins confer trust; rehash all evidence on every call.

    The narrow scope vocabulary is single_cohort (or SINGLE_COHORT_ONLY, SINGLE_COHORT_PATIENT_LEVEL_ONLY).
    Unknown scope values fail closed and need an upstream schema agreement.
    """
    from pca_research_agent.analysis.geo_series import is_geo
    gdc = dataset_id == GDC_DATASET_ID
    geo = is_geo(dataset_id)
    repository = "GDC" if gdc else "GEO" if geo else "cBioPortal"
    study_id = (dataset_id.split(":", 1)[-1] if isinstance(dataset_id, str) else "")
    if (not gdc and not geo and (not isinstance(dataset_id, str) or not dataset_id.startswith("cbioportal:")
                                 or not re.fullmatch(r"[A-Za-z0-9_-]+", study_id))) or method not in (
            {"survival_cox", "cohort_selection", "genomic_association"} if gdc
            else {"survival_cox"} if geo else USES):
        raise ValueError("PUBLIC_USE_NOT_COVERED: dataset_id must name one pinned cbioportal:<study_id>, "
                         "geo:<GSE> or gdc_biotab:TCGA-PRAD; method must be cohort_selection, "
                         "genomic_association or survival_cox (GEO: survival_cox only)")
    try:
        pins = load_pins()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(
            "TRUSTED_PUBLIC_ASSESSMENT_REQUIRED: PCA_UPSTREAM_ASSESSMENTS does not name a readable pinned "
            "upstream assessment JSON; unset it to use the evidence shipped with the package"
        ) from error
    matches = []
    for pin in pins:
        try:
            content = Path(pin["path"]).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != pin["sha256"]:
                continue
            document = json.loads(content)
            if document["status"] != "RESEARCHER_CONFIRMED_DRAFT":
                continue
            directory = Path(pin["source_metadata_dir"]).resolve(strict=True)
            sources = document["source_files_sha256"]
            if not isinstance(sources, dict) or not sources or (not gdc and "samples.json" not in sources):
                continue
            evidence, recorded_only = {}, []
            for name, expected in sources.items():
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("UNSAFE_EVIDENCE_PATH")
                if relative.suffix != ".json" and pin["hash_only"].get(name) == expected:
                    recorded_only.append(name)  # third-party document: recorded hash shipped, text not redistributed
                    continue
                path = (directory / relative).resolve(strict=True)
                if not path.is_relative_to(directory):
                    raise ValueError("UNSAFE_EVIDENCE_PATH")
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError("EVIDENCE_HASH_MISMATCH")
                evidence[name] = raw
            samples = [] if gdc else json.loads(evidence["samples.json"])
            if not gdc and (not isinstance(samples, list) or not samples
                    or any(not isinstance(s, dict) or not s.get("patientId") or not s.get("sampleId")
                           or s.get("studyId") != study_id for s in samples)):
                continue
            for assessment in document["positive_assessments"]:
                if ((assessment["repository"].lower() != "gdc" if gdc else assessment["repository"] != repository)
                        or assessment["study_id"] != (GDC_STUDY_ID if gdc else study_id)
                        or not isinstance(assessment.get("intended_uses"), list)
                        or method not in assessment["intended_uses"]
                        or assessment["use_scope"].lower() not in {"single_cohort", "single_cohort_only", "single_cohort_patient_level_only"}
                        or assessment["statistical_unit"].upper() != "PATIENT"
                        or assessment["identity_and_reuse"]["decision"] != "ACCEPT"
                        or assessment["access_and_license"]["decision"] != "ACCEPT"
                        or assessment["cohort_and_endpoint"]["decision"] not in {"ACCEPT", "ACCEPT_WITH_CONTROLS"}
                        or not assessment["assessment_id"]):
                    continue
                if gdc:
                    from pca_research_agent.analysis.gdc_biotab import validate_assessment
                    validate_assessment(assessment, evidence)
                if geo:
                    from pca_research_agent.analysis.geo_series import validate_assessment as validate_geo
                    validate_geo(assessment)
                matches.append(TrustedAssessment(
                    assessment, tuple(samples), tuple(sorted({digest, *sources.values()})),
                    tuple(sorted(evidence.items())), tuple(sorted(recorded_only)),
                ))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if len(matches) != 1 or method not in matches[0].assessment["intended_uses"]:
        raise ValueError("TRUSTED_PUBLIC_ASSESSMENT_REQUIRED")
    return matches[0]


def candidate_datasets():
    """Discovery hints only: callers must revalidate every candidate with trusted_assessment."""
    result = {GDC_DATASET_ID}
    try:
        for pin in load_pins():
            try:
                raw = Path(pin["path"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
                    continue
                for a in json.loads(raw)["positive_assessments"]:
                    if a.get("repository") == "cBioPortal" and isinstance(a.get("study_id"), str):
                        result.add("cbioportal:" + a["study_id"])
                    elif a.get("repository") == "GEO" and isinstance(a.get("study_id"), str):
                        result.add("geo:" + a["study_id"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return sorted(result)


def validate_release_selection(dataset_id, method, parameters, question=""):
    """Refuse explicit cross-release requests before parameter normalization or HTTP."""
    requested = set()
    bare = {d.split(":", 1)[1]: d for d in candidate_datasets() if d.startswith(("cbioportal:", "geo:"))}

    def collect(value):
        if isinstance(value, str):
            requested.update(re.findall(r"(?:cbioportal:[A-Za-z0-9_-]+|geo:GSE\d+|gdc_biotab:TCGA-PRAD)", value))
            # Bare study IDs name a release too ("prad_tcga, not prad_tcga_pan_can_atlas_2018"; R24-2).
            requested.update(d for study, d in bare.items() if re.search(
                r"(?<![A-Za-z0-9_:])" + re.escape(study) + r"(?![A-Za-z0-9_])", value))
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)
    collect(dataset_id)
    collect(parameters)
    collect(question)
    # GEO series count as releases too: one cohort per run, never pooled with cBioPortal or each other.
    cbio = {d for d in requested if d.startswith(("cbioportal:", "geo:"))}
    linkable = []
    if GDC_DATASET_ID in requested or len(cbio) > 1:
        try:
            gdc = trusted_assessment(GDC_DATASET_ID, method).assessment
            linkage = gdc.get("linkage", {})
            for candidate in candidate_datasets():
                if candidate.startswith("cbioportal:"):
                    try:
                        a = trusted_assessment(candidate, method).assessment
                        if linkage.get("key") and a["assessment_id"] in linkage.get("allowed_with", []):
                            linkable.append(candidate)
                    except ValueError:
                        continue
        except ValueError:
            pass
    if (not isinstance(dataset_id, str) or len(cbio) > 1
            or (GDC_DATASET_ID in requested and cbio and not cbio <= set(linkable))
            or (dataset_id.startswith(("cbioportal:", "geo:")) and cbio != {dataset_id})):
        hint = list(linkable)
        if not hint:
            for candidate in candidate_datasets():
                try:
                    trusted_assessment(candidate, method)
                    hint.append(candidate)
                except ValueError:
                    continue
        raise ValueError("PUBLIC_USE_NOT_COVERED: do not mix cBioPortal releases; "
                         f"linkable dataset(s) for Biotab: {linkable}; choose one admitted dataset: {hint}")


def endpoint_hint(endpoint):
    providers = []
    for dataset in candidate_datasets():
        try:
            a = trusted_assessment(dataset, "survival_cox").assessment
            if endpoint in a["cohort_and_endpoint"].get("endpoints", {}):
                providers.append(dataset)
        except ValueError:
            continue
    return f"Endpoint {endpoint} is not admitted; datasets listing it: {providers}"


def primary_samples(samples, assessment=None):
    """Keep the admitted samples without choosing arbitrarily among repeated patients.

    By default these are the "Primary Solid Tumor" samples. An assessment may instead pin
    `identity_and_reuse.sample_selection.included_sample_ids`, for studies whose sample-type
    labels do not separate primaries from metastases or models (prad_mskcc, prad_su2c_2019).
    """
    if len({s["sampleId"] for s in samples}) != len(samples):
        raise ValueError("DUPLICATE_PINNED_SAMPLE_ID")
    selection = ((assessment or {}).get("identity_and_reuse") or {}).get("sample_selection")
    if selection is not None:
        ids = selection.get("included_sample_ids") if isinstance(selection, dict) else None
        if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("INVALID_PINNED_SAMPLE_SELECTION")
        wanted = set(ids)
        primary = [s for s in samples if s["sampleId"] in wanted]
        if len(primary) != len(wanted):
            raise ValueError("SAMPLE_SELECTION_DIFFERS_FROM_PINNED_COHORT")
    else:
        primary = [s for s in samples if s.get("sampleType") == "Primary Solid Tumor"]
    if len({s["patientId"] for s in primary}) != len(primary):
        raise ValueError("PUBLIC_SLICE_REQUIRES_ONE_SAMPLE_PER_PATIENT: more than one primary sample for a patient")
    return primary


def endpoint_controls(assessment: dict, method: str, parameters: dict) -> bool:
    if assessment.get("study_id") == GDC_STUDY_ID and method == "genomic_association":
        from pca_research_agent.analysis.gdc_biotab import group_controls
        return group_controls(assessment, parameters)
    if method != "survival_cox":
        return True
    if assessment.get("study_id") == GDC_STUDY_ID:
        return (parameters.get("endpoint") == "BCR"
                and parameters.get("time") == "BCR_MONTHS"
                and parameters.get("event") == "BCR_STATUS"
                and parameters.get("time_unit") == "months"
                and isinstance(parameters.get("time_origin"), str)
                and bool(parameters["time_origin"].strip()))
    endpoint = parameters.get("endpoint")
    return (
        assessment["cohort_and_endpoint"].get("endpoints", {}).get(endpoint)
        == [parameters.get("time"), parameters.get("event")]
        and parameters.get("time_unit") == "months"
        and isinstance(parameters.get("time_origin"), str)
        and bool(parameters["time_origin"].strip())
    )


def _verify(component, binding):
    from pca_research_agent.analysis.dataset_passport import ComponentVerification, _digest

    digest, evidence = _digest(binding), ()

    def result(decision, limitation=None, controls=False):
        return ComponentVerification(component, digest, decision, evidence,
                                     controls_verified=controls,
                                     limitations=(limitation,) if limitation else ())

    items = list(binding["inputs"].values())
    if not items or any(i.get("source_type") != PUBLIC_SOURCE for i in items):
        return result("REVIEW_REQUIRED", "PUBLIC_USE_NOT_COVERED")
    datasets = {i["dataset_id"] for i in items}
    if len(datasets) != 1:
        try:
            validate_release_selection(sorted(datasets), binding["intended_use"], binding["parameters"])
        except ValueError as error:
            return result("REVIEW_REQUIRED", str(error))
    try:
        trusted = trusted_assessment(items[0]["dataset_id"], binding["intended_use"])
    except ValueError as error:
        return result("REVIEW_REQUIRED", str(error))
    evidence = trusted.evidence_sha256
    root = RUNS_ROOT.get()
    if root is None:
        return result("REVIEW_REQUIRED", "PUBLIC_FILE_CONTEXT_REQUIRED")
    try:
        tables = _tables(binding, root)
        gdc_patients = None
        if items[0]["dataset_id"] == GDC_DATASET_ID:
            from pca_research_agent.analysis.gdc_biotab import verify_fetch
            gdc_patients, linked_evidence = verify_fetch(root, binding, trusted, tables)
            evidence = tuple(sorted({*evidence, *linked_evidence}))
        if items[0]["dataset_id"].startswith("geo:"):
            from pca_research_agent.analysis.geo_series import verify_tables
            verify_tables(trusted, binding["intended_use"], binding["parameters"], tables)
        evidence = tuple(sorted({*evidence, *(i["sha256"] for i in items)}))
        if (component == "cohort_and_endpoint"
                and not endpoint_controls(trusted.assessment, binding["intended_use"], binding["parameters"])):
            return result("REVIEW_REQUIRED", "ENDPOINT_CONTROLS_NOT_VERIFIED")
        check_recipe_tables(binding, tables)
        if component == "identity_and_reuse":
            if gdc_patients is not None and binding["intended_use"] == "cohort_selection":
                _unique(tables["metadata"], "patient_id")
            else:
                _identity(binding, tables)
            patients = gdc_patients if gdc_patients is not None else {s["patientId"] for s in primary_samples(trusted.samples, trusted.assessment)}
            for table in tables.values():
                _unique(table, "patient_id")
                if any(row["patient_id"] not in patients for row in table[1]):
                    raise ValueError("PATIENT_NOT_IN_PINNED_SAMPLES")
        elif component == "cohort_and_endpoint":
            if gdc_patients is not None and binding["intended_use"] == "cohort_selection":
                _required(tables["metadata"], ["patient_id", *binding["parameters"]["filters"]])
            else:
                _cohort(binding, tables)
            decision = trusted.assessment[component]["decision"]
            return result(decision, controls=decision == "ACCEPT_WITH_CONTROLS")
        elif component == "measurement_and_processing":
            _measurement(binding, tables)
        elif component == "method_and_statistical_unit":
            check_method_unit(binding)
            if recipe_unit(binding["intended_use"], binding["parameters"]) != "PATIENT":
                raise ValueError("PUBLIC_USE_REQUIRES_PATIENT_UNIT")
    except (ValueError, TypeError, KeyError, OSError, csv.Error) as error:
        limitation = str(error) if isinstance(error, ValueError) and str(error).isupper() else "INVALID_PUBLIC_INPUT"
        return result("REJECT_FOR_THIS_USE", limitation)
    return result("ACCEPT")


def verify_identity_and_reuse(binding):
    return _verify("identity_and_reuse", binding)


def verify_access_and_license(binding):
    return _verify("access_and_license", binding)


def verify_cohort_and_endpoint(binding):
    return _verify("cohort_and_endpoint", binding)


def verify_measurement_and_processing(binding):
    return _verify("measurement_and_processing", binding)


def verify_method_and_statistical_unit(binding):
    return _verify("method_and_statistical_unit", binding)


VERIFIERS = {
    "identity_and_reuse": verify_identity_and_reuse,
    "access_and_license": verify_access_and_license,
    "cohort_and_endpoint": verify_cohort_and_endpoint,
    "measurement_and_processing": verify_measurement_and_processing,
    "method_and_statistical_unit": verify_method_and_statistical_unit,
}
