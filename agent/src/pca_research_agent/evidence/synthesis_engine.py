"""Deterministic execution helpers for E2d1 evidence synthesis."""

from __future__ import annotations

import csv
import hashlib
import math
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any


class SynthesisEngineError(RuntimeError):
    """Raised when a synthesis engine cannot produce a verified result."""


RATIO_MEASURES = frozenset({"HR", "RR", "OR", "IRR"})
IDENTITY_MEASURES = frozenset({"RD", "MD", "SMD", "BETA"})
SUPPORTED_MEASURES = frozenset(
    {*RATIO_MEASURES, *IDENTITY_MEASURES, "CORRELATION"}
)
MODELS = (
    "COMMON_EFFECT_INVERSE_VARIANCE",
    "RANDOM_EFFECTS_REML_KNHA",
)


class MetaforSynthesisRunner:
    """Execute paired generic inverse-variance models through R metafor."""

    def __init__(
        self,
        *,
        rscript: str | None = None,
        script_path: Path | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        resolved_rscript = rscript or shutil.which("Rscript")
        if not resolved_rscript:
            raise SynthesisEngineError(
                "Rscript is required for meta-analysis but was not found"
            )
        self._rscript = resolved_rscript
        self._script = (
            script_path.expanduser().resolve()
            if script_path is not None
            else Path(__file__).resolve().parent / "r" / "meta_analysis_v1.R"
        )
        if not self._script.is_file():
            raise SynthesisEngineError(
                "The registered meta-analysis script is missing"
            )
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._timeout_seconds = timeout_seconds

    def run(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        effect_measure: str,
    ) -> dict[str, Any]:
        effects = prepare_meta_inputs(
            records,
            effect_measure=effect_measure,
        )
        with tempfile.TemporaryDirectory(
            prefix="pca-synthesis-"
        ) as temp_dir:
            directory = Path(temp_dir)
            input_path = directory / "input.tsv"
            models_path = directory / "models.tsv"
            loo_path = directory / "leave_one_out.tsv"
            metadata_path = directory / "metadata.tsv"
            _write_inputs(input_path, effects)
            try:
                completed = subprocess.run(
                    [
                        self._rscript,
                        str(self._script),
                        str(input_path),
                        str(models_path),
                        str(loo_path),
                        str(metadata_path),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_seconds,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                raise SynthesisEngineError(
                    "R metafor execution failed before completion"
                ) from error
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout)[-2000:]
                raise SynthesisEngineError(
                    "R metafor execution failed: " + detail.strip()
                )
            models = _read_tsv(models_path)
            leave_one_out = _read_tsv(loo_path)
            metadata = {
                item["key"]: item["value"]
                for item in _read_tsv(metadata_path)
            }
        return _build_verified_result(
            effects=effects,
            effect_measure=effect_measure,
            models=models,
            leave_one_out=leave_one_out,
            metadata=metadata,
            script_sha256=hashlib.sha256(
                self._script.read_bytes()
            ).hexdigest(),
        )


def verify_meta_execution(
    records: Sequence[Mapping[str, Any]],
    *,
    effect_measure: str,
    input_effects: Sequence[Mapping[str, Any]],
    meta_analysis: Mapping[str, Any],
) -> None:
    """Independently recheck persisted meta-analysis inputs and common effect."""

    expected_effects = prepare_meta_inputs(
        records,
        effect_measure=effect_measure,
    )
    if len(input_effects) != len(expected_effects):
        raise SynthesisEngineError(
            "Persisted meta-analysis input count differs from source"
        )
    for actual, expected in zip(
        input_effects,
        expected_effects,
        strict=True,
    ):
        if (
            actual["pmid"] != expected["pmid"]
            or actual["transformation"] != expected["transformation"]
            or actual["standard_error_method"]
            != expected["standard_error_method"]
        ):
            raise SynthesisEngineError(
                "Persisted meta-analysis input identity differs from source"
            )
        for field in (
            "estimate",
            "lower_ci",
            "upper_ci",
            "ci_level",
            "transformed_estimate",
            "lower_standard_error",
            "upper_standard_error",
            "standard_error",
            "ci_asymmetry_ratio",
        ):
            if not math.isclose(
                float(actual[field]),
                float(expected[field]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise SynthesisEngineError(
                    "Persisted meta-analysis input differs from source"
                )
    expected_common = _independent_common_effect(
        expected_effects,
        effect_measure=effect_measure,
    )
    common = meta_analysis["common_effect"]
    if (
        common["model"] != "COMMON_EFFECT_INVERSE_VARIANCE"
        or common["k"] != len(expected_effects)
    ):
        raise SynthesisEngineError(
            "Persisted common-effect identity is invalid"
        )
    for field, expected in expected_common.items():
        if not math.isclose(
            float(common[field]),
            float(expected),
            rel_tol=1e-8,
            abs_tol=1e-10,
        ):
            raise SynthesisEngineError(
                "Persisted common-effect result failed recalculation"
            )
    random = meta_analysis["random_effects"]
    if (
        random["model"] != "RANDOM_EFFECTS_REML_KNHA"
        or random["k"] != len(expected_effects)
        or meta_analysis["primary_model_selected"]
    ):
        raise SynthesisEngineError(
            "Persisted random-effects identity is invalid"
        )
    _validate_heterogeneity(
        expected_effects,
        meta_analysis["heterogeneity"],
    )
    prediction = meta_analysis["prediction_interval"]
    if (len(expected_effects) < 5) is not (prediction is None):
        raise SynthesisEngineError(
            "Persisted prediction interval violates the k threshold"
        )
    leave_one_out = meta_analysis["leave_one_out"]
    if len(expected_effects) < 3:
        if leave_one_out:
            raise SynthesisEngineError(
                "Persisted leave-one-out violates the k threshold"
            )
    elif [item["omitted_pmid"] for item in leave_one_out] != [
        item["pmid"] for item in expected_effects
    ]:
        raise SynthesisEngineError(
            "Persisted leave-one-out PMID order is invalid"
        )


def prepare_meta_inputs(
    records: Sequence[Mapping[str, Any]],
    *,
    effect_measure: str,
) -> list[dict[str, Any]]:
    if effect_measure not in SUPPORTED_MEASURES:
        raise SynthesisEngineError(
            "Effect measure is not supported for meta-analysis"
        )
    if len(records) < 2:
        raise SynthesisEngineError(
            "Meta-analysis requires at least two studies"
        )
    effects: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        pmid = str(record["pmid"])
        if pmid in seen:
            raise SynthesisEngineError(
                "Only one independent effect per PMID is allowed"
            )
        seen.add(pmid)
        if record["effect_measure"] != effect_measure:
            raise SynthesisEngineError(
                "Meta-analysis effects must use one measure"
            )
        estimate = _finite(record["estimate"], "estimate")
        lower = _finite(record["lower_ci"], "lower_ci")
        upper = _finite(record["upper_ci"], "upper_ci")
        ci_level = _finite(record["ci_level"], "ci_level")
        if not 0 < ci_level < 1 or not lower <= estimate <= upper:
            raise SynthesisEngineError(
                "Effect confidence interval is invalid"
            )
        transformed, transformed_lower, transformed_upper, method = (
            _transform_effect(
                estimate,
                lower,
                upper,
                effect_measure=effect_measure,
            )
        )
        z_value = NormalDist().inv_cdf(0.5 + ci_level / 2)
        lower_standard_error = (
            transformed - transformed_lower
        ) / z_value
        upper_standard_error = (
            transformed_upper - transformed
        ) / z_value
        if (
            not math.isfinite(lower_standard_error)
            or not math.isfinite(upper_standard_error)
            or lower_standard_error <= 0
            or upper_standard_error <= 0
        ):
            raise SynthesisEngineError(
                "Effect confidence interval cannot produce a positive SE"
            )
        standard_error = (
            lower_standard_error + upper_standard_error
        ) / 2
        ci_asymmetry_ratio = max(
            lower_standard_error,
            upper_standard_error,
        ) / min(
            lower_standard_error,
            upper_standard_error,
        )
        effects.append(
            {
                "pmid": pmid,
                "estimate": estimate,
                "lower_ci": lower,
                "upper_ci": upper,
                "ci_level": ci_level,
                "transformation": method,
                "transformed_estimate": transformed,
                "lower_standard_error": lower_standard_error,
                "upper_standard_error": upper_standard_error,
                "standard_error": standard_error,
                "standard_error_method": (
                    "AVERAGED_FROM_TWO_SIDED_CI"
                ),
                "ci_asymmetry_ratio": ci_asymmetry_ratio,
            }
        )
    return effects


def _build_verified_result(
    *,
    effects: list[dict[str, Any]],
    effect_measure: str,
    models: list[dict[str, str]],
    leave_one_out: list[dict[str, str]],
    metadata: Mapping[str, str],
    script_sha256: str,
) -> dict[str, Any]:
    if [item.get("model") for item in models] != list(MODELS):
        raise SynthesisEngineError(
            "R engine returned an unexpected model set or order"
        )
    parsed_models = [
        _parse_model(item, effect_measure=effect_measure)
        for item in models
    ]
    common, random = parsed_models
    expected_common = _independent_common_effect(
        effects,
        effect_measure=effect_measure,
    )
    for field in (
        "estimate_transformed",
        "standard_error",
        "lower_ci_transformed",
        "upper_ci_transformed",
        "p_value",
    ):
        if not math.isclose(
            common[field],
            expected_common[field],
            rel_tol=1e-8,
            abs_tol=1e-10,
        ):
            raise SynthesisEngineError(
                "R common-effect output failed independent recalculation"
            )
    random_raw = models[1]
    heterogeneity = {
        "q": _bounded_float(random_raw["q"], minimum=0),
        "df": _integer(random_raw["q_df"], minimum=1),
        "p_value": _bounded_float(
            random_raw["q_p_value"],
            minimum=0,
            maximum=1,
        ),
        "i_squared": _bounded_float(
            random_raw["i_squared"],
            minimum=0,
            maximum=100,
        ),
        "tau_squared": _bounded_float(
            random_raw["tau_squared"],
            minimum=0,
        ),
    }
    _validate_heterogeneity(effects, heterogeneity)
    prediction = _prediction_interval(
        metadata,
        effect_measure=effect_measure,
        k=len(effects),
    )
    loo = _parse_leave_one_out(
        leave_one_out,
        effects=effects,
        effect_measure=effect_measure,
    )
    warnings = [
        (
            "Both common-effect and random-effects results are reported; "
            "the Runtime does not automatically select a primary model."
        ),
        (
            "Small-study-effect and publication-bias tests were not "
            "performed."
        ),
    ]
    if len(effects) < 5:
        warnings.append(
            "Prediction interval was not calculated because k < 5; "
            "heterogeneity estimates may also be unstable with few studies."
        )
    if len(effects) < 3:
        warnings.append(
            "Leave-one-out analysis was not calculated because k < 3."
        )
    asymmetric_pmids = [
        item["pmid"]
        for item in effects
        if item["ci_asymmetry_ratio"] > 1.1
    ]
    if asymmetric_pmids:
        warnings.append(
            "At least one transformed confidence interval was asymmetric "
            "around its point estimate. The generic inverse-variance SE "
            "uses the average of the lower- and upper-side SEs; affected "
            f"PMIDs: {', '.join(asymmetric_pmids)}."
        )
    return {
        "input_effects": effects,
        "meta_analysis": {
            "method": "GENERIC_INVERSE_VARIANCE",
            "confidence_level": 0.95,
            "common_effect": common,
            "random_effects": random,
            "heterogeneity": heterogeneity,
            "prediction_interval": prediction,
            "leave_one_out": loo,
            "primary_model_selected": False,
        },
        "engine_provenance": {
            "engine": "R_METAFOR",
            "engine_version": _required_text(
                metadata.get("metafor_version"),
                "metafor version",
            ),
            "r_version": _required_text(
                metadata.get("r_version"),
                "R version",
            ),
            "script_sha256": script_sha256,
        },
        "qc": {
            "status": "PASS",
            "checks": [
                "EXACT_STUDY_SET_AND_ORDER",
                "ONE_EFFECT_PER_PMID",
                "EFFECT_MEASURE_COMPATIBILITY",
                "CI_TO_SE_TRANSFORMATION",
                "CI_ASYMMETRY_RECORDED",
                "COMMON_EFFECT_INDEPENDENT_RECALCULATION",
                "HETEROGENEITY_COHERENCE",
                "PAIRED_MODELS_REPORTED",
                "NO_AUTOMATIC_PRIMARY_MODEL",
                "NO_SMALL_STUDY_EFFECT_TEST",
                "FINITE_OUTPUTS",
            ],
            "independent_common_effect_recalculated": True,
            "exact_study_set_preserved": True,
            "no_significance_vote_counting": True,
            "small_study_effect_test_performed": False,
        },
        "warnings": warnings,
    }


def _transform_effect(
    estimate: float,
    lower: float,
    upper: float,
    *,
    effect_measure: str,
) -> tuple[float, float, float, str]:
    if effect_measure in RATIO_MEASURES:
        if lower <= 0:
            raise SynthesisEngineError(
                "Ratio effects require positive confidence limits"
            )
        return (
            math.log(estimate),
            math.log(lower),
            math.log(upper),
            "LOG",
        )
    if effect_measure in IDENTITY_MEASURES:
        return estimate, lower, upper, "IDENTITY"
    if not (-1 < lower <= estimate <= upper < 1):
        raise SynthesisEngineError(
            "Correlation meta-analysis requires CI bounds inside (-1, 1)"
        )
    return (
        math.atanh(estimate),
        math.atanh(lower),
        math.atanh(upper),
        "FISHER_Z",
    )


def _inverse(value: float, *, effect_measure: str) -> float:
    if effect_measure in RATIO_MEASURES:
        return math.exp(value)
    if effect_measure == "CORRELATION":
        return math.tanh(value)
    return value


def _parse_model(
    raw: Mapping[str, str],
    *,
    effect_measure: str,
) -> dict[str, Any]:
    transformed = _finite(raw["estimate"], "model estimate")
    lower = _finite(raw["lower_ci"], "model lower CI")
    upper = _finite(raw["upper_ci"], "model upper CI")
    if not lower <= transformed <= upper:
        raise SynthesisEngineError(
            "Model estimate is outside its confidence interval"
        )
    return {
        "model": raw["model"],
        "k": _integer(raw["k"], minimum=2),
        "estimate": _inverse(transformed, effect_measure=effect_measure),
        "standard_error": _positive(raw["standard_error"]),
        "lower_ci": _inverse(lower, effect_measure=effect_measure),
        "upper_ci": _inverse(upper, effect_measure=effect_measure),
        "p_value": _bounded_float(
            raw["p_value"],
            minimum=0,
            maximum=1,
        ),
        "estimate_transformed": transformed,
        "lower_ci_transformed": lower,
        "upper_ci_transformed": upper,
    }


def _independent_common_effect(
    effects: Sequence[Mapping[str, Any]],
    *,
    effect_measure: str,
) -> dict[str, float]:
    weights = [1 / float(item["standard_error"]) ** 2 for item in effects]
    total = sum(weights)
    estimate = sum(
        weight * float(item["transformed_estimate"])
        for weight, item in zip(weights, effects, strict=True)
    ) / total
    standard_error = math.sqrt(1 / total)
    z = NormalDist().inv_cdf(0.975)
    lower = estimate - z * standard_error
    upper = estimate + z * standard_error
    p_value = 2 * (
        1 - NormalDist().cdf(abs(estimate / standard_error))
    )
    return {
        "estimate": _inverse(estimate, effect_measure=effect_measure),
        "standard_error": standard_error,
        "lower_ci": _inverse(lower, effect_measure=effect_measure),
        "upper_ci": _inverse(upper, effect_measure=effect_measure),
        "p_value": p_value,
        "estimate_transformed": estimate,
        "lower_ci_transformed": lower,
        "upper_ci_transformed": upper,
    }


def _validate_heterogeneity(
    effects: Sequence[Mapping[str, Any]],
    heterogeneity: Mapping[str, Any],
) -> None:
    if int(heterogeneity["df"]) != len(effects) - 1:
        raise SynthesisEngineError(
            "R heterogeneity degrees of freedom are inconsistent"
        )
    weights = [1 / float(item["standard_error"]) ** 2 for item in effects]
    pooled = sum(
        weight * float(item["transformed_estimate"])
        for weight, item in zip(weights, effects, strict=True)
    ) / sum(weights)
    expected_q = sum(
        weight * (float(item["transformed_estimate"]) - pooled) ** 2
        for weight, item in zip(weights, effects, strict=True)
    )
    if not math.isclose(
        float(heterogeneity["q"]),
        expected_q,
        rel_tol=1e-8,
        abs_tol=1e-10,
    ):
        raise SynthesisEngineError(
            "R heterogeneity Q failed independent recalculation"
        )
    expected_i2 = (
        max(0.0, (expected_q - (len(effects) - 1)) / expected_q) * 100
        if expected_q > 0
        else 0.0
    )
    if not math.isclose(
        float(heterogeneity["i_squared"]),
        expected_i2,
        rel_tol=1e-7,
        abs_tol=1e-7,
    ):
        raise SynthesisEngineError(
            "R I-squared failed independent recalculation"
        )


def _prediction_interval(
    metadata: Mapping[str, str],
    *,
    effect_measure: str,
    k: int,
) -> dict[str, float] | None:
    lower_raw = metadata.get("prediction_lower", "")
    upper_raw = metadata.get("prediction_upper", "")
    if k < 5:
        if lower_raw not in {"", "NA"} or upper_raw not in {"", "NA"}:
            raise SynthesisEngineError(
                "Prediction interval was returned below the k threshold"
            )
        return None
    lower = _finite(lower_raw, "prediction lower")
    upper = _finite(upper_raw, "prediction upper")
    if lower > upper:
        raise SynthesisEngineError("Prediction interval is reversed")
    return {
        "lower": _inverse(lower, effect_measure=effect_measure),
        "upper": _inverse(upper, effect_measure=effect_measure),
    }


def _parse_leave_one_out(
    rows: Sequence[Mapping[str, str]],
    *,
    effects: Sequence[Mapping[str, Any]],
    effect_measure: str,
) -> list[dict[str, Any]]:
    if len(effects) < 3:
        if rows:
            raise SynthesisEngineError(
                "Leave-one-out output was returned below the k threshold"
            )
        return []
    expected = [str(item["pmid"]) for item in effects]
    if [item.get("omitted_pmid") for item in rows] != expected:
        raise SynthesisEngineError(
            "Leave-one-out output does not preserve PMID order"
        )
    parsed = []
    for row in rows:
        estimate = _finite(row["estimate"], "leave-one-out estimate")
        lower = _finite(row["lower_ci"], "leave-one-out lower")
        upper = _finite(row["upper_ci"], "leave-one-out upper")
        if not lower <= estimate <= upper:
            raise SynthesisEngineError(
                "Leave-one-out estimate is outside its interval"
            )
        parsed.append(
            {
                "omitted_pmid": row["omitted_pmid"],
                "estimate": _inverse(
                    estimate,
                    effect_measure=effect_measure,
                ),
                "lower_ci": _inverse(
                    lower,
                    effect_measure=effect_measure,
                ),
                "upper_ci": _inverse(
                    upper,
                    effect_measure=effect_measure,
                ),
            }
        )
    return parsed


def _write_inputs(
    path: Path,
    effects: Sequence[Mapping[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["pmid", "yi", "sei"],
            delimiter="\t",
        )
        writer.writeheader()
        for item in effects:
            writer.writerow(
                {
                    "pmid": item["pmid"],
                    "yi": format(
                        float(item["transformed_estimate"]),
                        ".17g",
                    ),
                    "sei": format(
                        float(item["standard_error"]),
                        ".17g",
                    ),
                }
            )


def _read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SynthesisEngineError("R engine did not write an output file")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _finite(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise SynthesisEngineError(f"{label} is not numeric") from error
    if not math.isfinite(result):
        raise SynthesisEngineError(f"{label} must be finite")
    return result


def _positive(value: Any) -> float:
    result = _finite(value, "standard error")
    if result <= 0:
        raise SynthesisEngineError("Standard error must be positive")
    return result


def _bounded_float(
    value: Any,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    result = _finite(value, "bounded statistic")
    if result < minimum or (
        maximum is not None and result > maximum
    ):
        raise SynthesisEngineError("Statistic is outside its allowed range")
    return result


def _integer(value: Any, *, minimum: int) -> int:
    result = _finite(value, "integer statistic")
    if not result.is_integer() or result < minimum:
        raise SynthesisEngineError("Integer statistic is invalid")
    return int(result)


def _required_text(value: str | None, label: str) -> str:
    if value is None or not value.strip():
        raise SynthesisEngineError(f"{label} is missing")
    return value.strip()
