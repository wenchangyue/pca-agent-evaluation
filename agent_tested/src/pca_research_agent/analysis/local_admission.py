"""D-258 deterministic admission for declared researcher-owned local TSVs.

Confirmation records a researcher declaration, not an admission decision. Every
component reopens the bound bytes; no component consumes caller verdict fields.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from contextvars import ContextVar
from pathlib import Path

from pca_research_agent.analysis.admission_checks import (
    _cohort,
    _identity,
    _measurement,
    _read_private,
    _tables,
    check_method_unit,
    check_recipe_tables,
    recipe_unit,
)
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    write_private,
)

LOCAL_SOURCE = "LOCAL_RESEARCHER_TABLE"
PUBLIC_LIMITATION = "PUBLIC_OR_UNDECLARED_DATA_REQUIRES_UPSTREAM_ASSESSMENT"
RUNS_ROOT: ContextVar[Path | None] = ContextVar("local_admission_runs_root", default=None)
_PUBLIC = re.compile(r"GSE|GSM|GDS|SRP|SRR|SRX|PRJNA|PRJEB|ERP|EGA|phs|TCGA|cbio|PanCan|ICGC|GTEx", re.IGNORECASE)
_PUBLIC_SAMPLE = re.compile(
    r"\bTCGA-[A-Z0-9]{2}-[A-Z0-9]{4}|\bGS[MEN]\d{3,}\b|\b[SED]RR\d{5,}\b|"
    r"\bSAM[NED][A-Z]?\d{5,}\b|\bEGA[A-Z]\d{8,}\b|\bphs\d{6}\b",
    re.IGNORECASE,
)
_IDENTIFIER_HEADERS = {
    re.sub(r"[_\-\s]", "", name) for name in (
        "name", "first_name", "last_name", "full_name", "patient_name", "mrn",
        "medical_record_number", "ssn", "social_security_number", "address", "street",
        "zip", "zipcode", "postcode", "phone", "telephone", "email", "dob",
        "date_of_birth", "birth_date",
    )
}
_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
_DATE = re.compile(r"(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})(?!\d)")
_SSN = re.compile(r"(?<!\d)\d{3}[- ]\d{2}[- ]\d{4}(?!\d)")
_PHONE = re.compile(r"^(\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}$")
_INTERNATIONAL_PHONE = re.compile(r"^\+\d{8,15}$")


def _screen_identifiers(tables):
    for headers, rows in tables.values():
        if any(re.sub(r"[_\-\s]", "", h.lower()) in _IDENTIFIER_HEADERS for h in headers):
            raise ValueError("IDENTIFYING_HEADER")
        for row in rows:
            for value in row.values():
                if _EMAIL.search(value) or _DATE.search(value) or _SSN.search(value):
                    raise ValueError("IDENTIFYING_CELL")
                if _INTERNATIONAL_PHONE.fullmatch(value):
                    raise ValueError("IDENTIFYING_CELL")
                try:
                    float(value)
                except ValueError:
                    if _PHONE.fullmatch(value):
                        raise ValueError("IDENTIFYING_CELL") from None


def _confirmation_path(binding, digest):
    return f"{binding['task_id']}/local_data_use/{digest}.json"


def _check_declaration(value):
    if (not isinstance(value, dict) or not isinstance(value.get("researcher_id"), str) or not value["researcher_id"].strip()
            or value.get("rights_to_use") is not True or value.get("deidentified") is not True
            or not isinstance(value.get("ethics_basis"), str) or not value["ethics_basis"].strip()):
        raise ValueError("EXPLICIT_RESEARCHER_RIGHTS_ETHICS_AND_DEIDENTIFICATION_REQUIRED")


def _verify(component, binding):
    from pca_research_agent.analysis.dataset_passport import ComponentVerification, _digest

    digest = _digest(binding)
    evidence = ()

    def result(decision, limitation=None):
        return ComponentVerification(component, digest, decision, evidence,
                                     limitations=(limitation,) if limitation else ())

    if any(item.get("source_type") != LOCAL_SOURCE or _PUBLIC.search(item["dataset_id"])
           for item in binding["inputs"].values()):
        return result("REVIEW_REQUIRED", PUBLIC_LIMITATION)
    root = RUNS_ROOT.get()
    if root is None:
        return result("REVIEW_REQUIRED", "LOCAL_FILE_CONTEXT_REQUIRED")
    try:
        tables = _tables(binding, root)
        evidence = tuple(sorted({item["sha256"] for item in binding["inputs"].values()}))
        if any(_PUBLIC_SAMPLE.search(value)
               for headers, rows in tables.values()
               for value in [*headers, *(value for row in rows for value in row.values())]):
            return result("REVIEW_REQUIRED", PUBLIC_LIMITATION)
        check_recipe_tables(binding, tables)
        if component == "identity_and_reuse":
            _identity(binding, tables)
        elif component == "access_and_license":
            _screen_identifiers(tables)
            try:
                content = _read_private(root, _confirmation_path(binding, digest), binding["task_id"])
            except FileNotFoundError:
                return result("REVIEW_REQUIRED", "LOCAL_DATA_USE_CONFIRMATION_REQUIRED")
            confirmation = json.loads(content)
            _check_declaration(confirmation)
            if confirmation.get("binding") != binding or confirmation.get("binding_sha256") != digest:
                raise ValueError("CONFIRMATION_BINDING_MISMATCH")
            evidence += (hashlib.sha256(content).hexdigest(),)
        elif component == "cohort_and_endpoint":
            _cohort(binding, tables)
        elif component == "measurement_and_processing":
            _measurement(binding, tables)
        elif component == "method_and_statistical_unit":
            check_method_unit(binding)
    except (ValueError, TypeError, KeyError, OSError, csv.Error) as error:
        # Never include table contents (including identifying cells) in diagnostics.
        limitation = str(error) if isinstance(error, ValueError) and str(error).isupper() else "INVALID_LOCAL_INPUT_OR_CONFIRMATION"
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


def confirm_local_data_use(*, runs_root: Path, task_id: str, plan_id: str, work_node_id: str,
                           inputs: dict, researcher_id: str, rights_to_use: bool,
                           ethics_basis: str, deidentified: bool) -> dict:
    """Use the preparation record as `inputs`; reprepare it against native sources.

    The existing record carries method, parameters, input roles and source bundle.
    Its hashes and source claims are reverified, never accepted as verdicts. The
    statistical unit is determined by the recipe, not by the declaration.
    """
    from pca_research_agent.analysis.dataset_passport import _digest, prepare_native_recipe_binding

    declaration = {"researcher_id": researcher_id, "rights_to_use": rights_to_use,
                   "ethics_basis": ethics_basis, "deidentified": deidentified}
    try:
        _check_declaration(declaration)
    except ValueError as error:
        raise ValueError(
            "EXPLICIT_RESEARCHER_RIGHTS_ETHICS_AND_DEIDENTIFICATION_REQUIRED: "
            "researcher_id and ethics_basis must be nonempty strings; "
            "rights_to_use and deidentified must both be true"
        ) from error
    if inputs.get("task_id") != task_id:
        raise ValueError("inputs.task_id must equal task_id; pass the record returned by prepare_task_analysis_inputs for this task")
    if any(item.get("source_type") != LOCAL_SOURCE for item in inputs["inputs"].values()):
        raise ValueError("Every inputs.inputs role must have source_type equal to LOCAL_RESEARCHER_TABLE")
    root = runs_root.expanduser().resolve()
    binding = prepare_native_recipe_binding(
        runs_root=root, task_id=task_id, plan_id=plan_id, work_node_id=work_node_id,
        decomposition_bundle_id=inputs["decomposition_bundle_id"], method=inputs["method"],
        parameters=inputs["parameters"], inputs=inputs["inputs"],
        statistical_unit=recipe_unit(inputs["method"], inputs["parameters"]),
    )
    digest = _digest(binding)
    content = canonical_json_bytes(
        {"binding": binding, "binding_sha256": digest, **declaration},
        error_type=ValueError, error_message="Invalid local data use confirmation",
    )
    relative = _confirmation_path(binding, digest)
    path = root / relative
    ensure_private_directory_chain(root, path.parent, error_type=ValueError,
                                   invalid_directory_message="Unsafe confirmation directory", create=True)
    write_private(path, content, cleanup_on_error=True)
    fsync_directory(path.parent)
    return {"status": "LOCAL_DATA_USE_CONFIRMED_NOT_AUTHORIZED", "binding_sha256": digest,
            "artifact": artifact_reference(artifact_type="local_data_use_confirmation",
                                           relative_path=relative, content=content),
            "passport_verified": False, "execution_authorized": False}
