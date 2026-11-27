"""Deterministic bound-table checks shared by local and public admission."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import stat
from collections import Counter, defaultdict
from pathlib import Path

from pca_research_agent.analysis.recipes import prepare_recipe


def recipe_unit(method: str, parameters: dict) -> str:
    if method == "cohort_selection":
        return {"patient_id": "PATIENT", "sample_id": "SAMPLE"}[parameters["unit"]]
    return {
        "genomic_association": "PATIENT", "survival_cox": "PATIENT",
        "differential_expression": "SAMPLE", "single_cell_preprocess": "CELL→SAMPLE",
        "preranked_enrichment": "GENE",
    }[method]


def _read_private(root: Path, relative: str, task_id: str) -> bytes:
    from pca_research_agent.analysis.input_preparation import MAX_INPUT_BYTES

    path = Path(relative)
    if (path.is_absolute() or ".." in path.parts or len(path.parts) < 2
            or path.parts[0] != task_id or path.as_posix() != relative):
        raise ValueError("UNSAFE_TASK_PATH")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("UNSAFE_TASK_PATH")
    metadata = current.stat()
    if (not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077 or metadata.st_size > MAX_INPUT_BYTES):
        raise ValueError("UNSAFE_OR_OVERSIZED_FILE")
    with current.open("rb") as handle:
        content = handle.read(MAX_INPUT_BYTES + 1)
    if len(content) > MAX_INPUT_BYTES:
        raise ValueError("OVERSIZED_FILE")
    return content


def _tables(binding: dict, root: Path) -> dict:
    tables = {}
    for role, item in binding["inputs"].items():
        content = _read_private(root, item["relative_path"], binding["task_id"])
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError("INPUT_HASH_MISMATCH")
        parsed = list(csv.reader(io.StringIO(content.decode("utf-8-sig")), delimiter="\t", strict=True))
        if (len(parsed) < 2 or not all(parsed[0]) or len(set(parsed[0])) != len(parsed[0])
                or any(len(row) != len(parsed[0]) for row in parsed[1:])):
            raise ValueError("INVALID_TSV")
        tables[role] = (parsed[0], [dict(zip(parsed[0], row, strict=True)) for row in parsed[1:]])
    return tables


def _required(table, columns):
    headers, rows = table
    if not set(columns) <= set(headers):
        raise ValueError("MISSING_REQUIRED_COLUMNS")
    if any(row[column].strip().lower() in {"", "na", "nan", "null"}
           for row in rows for column in columns):
        raise ValueError("MISSING_REQUIRED_VALUES")


def _unique(table, column):
    _required(table, [column])
    values = [row[column] for row in table[1]]
    if len(values) != len(set(values)):
        raise ValueError("DUPLICATE_UNIT_OR_GENE_ID")


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("NONFINITE_NUMERIC_VALUE")
    return number


def _identity(binding, tables):
    if len({item["dataset_id"] for item in binding["inputs"].values()}) != 1:
        raise ValueError("MULTIPLE_LOCAL_DATASETS")
    method, p = binding["intended_use"], binding["parameters"]
    if method in {"genomic_association", "survival_cox"}:
        _unique(tables["table"], "patient_id")
    elif method == "cohort_selection":
        _required(tables["metadata"], ["patient_id", "sample_id"])
        _unique(tables["metadata"], "sample_id")
        _unique(tables["metadata"], p["unit"])
    elif method in {"differential_expression", "single_cell_preprocess"}:
        meta, counts = tables["metadata"], tables["counts"]
        unit = "sample_id" if method == "differential_expression" else "cell_id"
        _unique(meta, unit)
        _required(meta, ["patient_id", "sample_id"])
        _unique(counts, "gene_id")
        if set(counts[0]) - {"gene_id"} != {row[unit] for row in meta[1]}:
            raise ValueError("COUNTS_METADATA_UNIT_MISMATCH")
        if method == "differential_expression":
            _required(meta, [p["condition"]])
            groups = {p["reference"], p["contrast"]}
            if {row[p["condition"]] for row in meta[1]} != groups:
                raise ValueError("CONDITION_GROUP_MISMATCH")
            if p["pair_by"] is None:
                _unique(meta, "patient_id")
            else:
                pairs = defaultdict(Counter)
                for row in meta[1]:
                    pairs[row["patient_id"]][row[p["condition"]]] += 1
                if any(counts != Counter({group: 1 for group in groups}) for counts in pairs.values()):
                    raise ValueError("INCONSISTENT_PATIENT_PAIRING")
        else:
            patients = defaultdict(set)
            for row in meta[1]:
                patients[row["sample_id"]].add(row["patient_id"])
            if any(len(ids) != 1 for ids in patients.values()):
                raise ValueError("SAMPLE_MAPS_TO_MULTIPLE_PATIENTS")
    elif method == "preranked_enrichment":
        _unique(tables["ranks"], "gene_id")


def _cohort(binding, tables):
    method, p = binding["intended_use"], binding["parameters"]
    if method == "cohort_selection":
        _required(tables["metadata"], ["patient_id", "sample_id", *p["filters"]])
    elif method == "genomic_association":
        table = tables["table"]
        grouped = p.get("mode") == "gene_by_group"
        gene_column = p.get("gene", "") + ("_ALTERED" if p.get("kind") in {"cna", "alteration"} else "")
        features = [gene_column] if grouped or p.get("mode") == "gene_frequency" else [p["feature_a"], p["feature_b"]]
        _required(table, ["patient_id", *features, *([p["group_column"]] if grouped else [])])
        if any(_number(row[col]) not in {0, 1} for row in table[1] for col in features):
            raise ValueError("FEATURES_MUST_BE_BINARY")
    elif method == "survival_cox":
        if any(not isinstance(p.get(key), str) or not p[key].strip()
               for key in ("endpoint", "time_unit", "time_origin")):
            raise ValueError("EXPLICIT_ENDPOINT_SEMANTICS_REQUIRED")
        table = tables["table"]
        _required(table, ["patient_id", p["time"], p["event"], p["exposure"], *p["covariates"]])
        if any(_number(row[p["event"]]) not in {0, 1} or _number(row[p["time"]]) <= 0
               for row in table[1]):
            raise ValueError("INVALID_SURVIVAL_TIME_OR_EVENT")
    elif method == "differential_expression":
        _required(tables["metadata"], ["patient_id", "sample_id", p["condition"], *p["covariates"]])
        _required(tables["counts"], ["gene_id"])
    elif method == "single_cell_preprocess":
        _required(tables["metadata"], ["patient_id", "sample_id", "cell_id"])
        _required(tables["counts"], ["gene_id"])
    elif method == "preranked_enrichment":
        _required(tables["ranks"], ["gene_id", "stat"])
        _required(tables["gene_sets"], ["pathway", "gene_id"])


def _measurement(binding, tables):
    # Categorical columns remain categorical; any numeric value must be finite.
    for _, rows in tables.values():
        for row in rows:
            for value in row.values():
                try:
                    number = float(value)
                except ValueError:
                    continue
                if not math.isfinite(number):
                    raise ValueError("NONFINITE_NUMERIC_VALUE")
    if binding["intended_use"] in {"differential_expression", "single_cell_preprocess"}:
        table = tables["counts"]
        _unique(table, "gene_id")
        if len(table[0]) < 2:
            raise ValueError("COUNTS_REQUIRE_UNITS")
        for row in table[1]:
            for column in set(table[0]) - {"gene_id"}:
                number = _number(row[column])
                if number < 0 or not number.is_integer():
                    raise ValueError("COUNTS_MUST_BE_NONNEGATIVE_INTEGERS")
    elif binding["intended_use"] == "preranked_enrichment":
        _unique(tables["ranks"], "gene_id")
        _required(tables["ranks"], ["stat"])
        for row in tables["ranks"][1]:
            _number(row["stat"])


def check_recipe_tables(binding, tables):
    recipe = prepare_recipe(binding["intended_use"], binding["parameters"])
    if (recipe["status"] != "RECIPE_PREPARED_NOT_AUTHORIZED"
            or recipe["recipe_sha256"] != binding["recipe_sha256"]
            or set(recipe["input_roles"]) != set(tables)):
        raise ValueError("RECIPE_BINDING_MISMATCH")


def check_method_unit(binding):
    if binding["statistical_unit"] != recipe_unit(binding["intended_use"], binding["parameters"]):
        raise ValueError("STATISTICAL_UNIT_MISMATCH")
