"""Fit fixed Cox models with lifelines and emit machine-readable estimates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("public", "hidden"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    np.random.seed(42)
    data = pd.read_csv(args.input)
    if args.mode == "public":
        payload = _fit_public(data)
    else:
        payload = _fit_hidden(data)
    args.output.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return 0


def _fit_public(data: pd.DataFrame) -> dict[str, float | int]:
    required = {
        "pfs_months",
        "pfs_event",
        "tp53_mutant",
        "age",
        "path_t_advanced",
        "erg_sv_positive",
    }
    _require_columns(data, required)
    primary_data = data[["pfs_months", "pfs_event", "tp53_mutant"]].copy()
    primary = CoxPHFitter()
    primary.fit(
        primary_data,
        duration_col="pfs_months",
        event_col="pfs_event",
        show_progress=False,
    )
    adjusted_data = data[
        [
            "pfs_months",
            "pfs_event",
            "tp53_mutant",
            "age",
            "path_t_advanced",
            "erg_sv_positive",
        ]
    ].dropna()
    adjusted = CoxPHFitter()
    adjusted.fit(
        adjusted_data,
        duration_col="pfs_months",
        event_col="pfs_event",
        show_progress=False,
    )
    return {
        "n_total": len(primary_data),
        "events_total": int(primary_data["pfs_event"].sum()),
        "primary_hazard_ratio": float(primary.hazard_ratios_["tp53_mutant"]),
        "primary_ci_low": float(
            np.exp(primary.confidence_intervals_.loc["tp53_mutant", "95% lower-bound"])
        ),
        "primary_ci_high": float(
            np.exp(primary.confidence_intervals_.loc["tp53_mutant", "95% upper-bound"])
        ),
        "primary_wald_p": float(primary.summary.loc["tp53_mutant", "p"]),
        "adjusted_n": len(adjusted_data),
        "adjusted_events": int(adjusted_data["pfs_event"].sum()),
        "adjusted_tp53_hazard_ratio": float(
            adjusted.hazard_ratios_["tp53_mutant"]
        ),
        "adjusted_tp53_ci_low": float(
            np.exp(
                adjusted.confidence_intervals_.loc[
                    "tp53_mutant",
                    "95% lower-bound",
                ]
            )
        ),
        "adjusted_tp53_ci_high": float(
            np.exp(
                adjusted.confidence_intervals_.loc[
                    "tp53_mutant",
                    "95% upper-bound",
                ]
            )
        ),
        "adjusted_tp53_wald_p": float(adjusted.summary.loc["tp53_mutant", "p"]),
    }


def _fit_hidden(data: pd.DataFrame) -> dict[str, float | int]:
    required = {"duration", "event", "exposure", "auxiliary"}
    _require_columns(data, required)
    primary_data = data[["duration", "event", "exposure"]].copy()
    primary = CoxPHFitter()
    primary.fit(primary_data, duration_col="duration", event_col="event")
    adjusted_data = data[
        ["duration", "event", "exposure", "auxiliary"]
    ].dropna()
    adjusted = CoxPHFitter()
    adjusted.fit(adjusted_data, duration_col="duration", event_col="event")
    return {
        "n_total": len(primary_data),
        "events_total": int(primary_data["event"].sum()),
        "primary_hazard_ratio": float(primary.hazard_ratios_["exposure"]),
        "primary_wald_p": float(primary.summary.loc["exposure", "p"]),
        "adjusted_hazard_ratio": float(adjusted.hazard_ratios_["exposure"]),
        "adjusted_wald_p": float(adjusted.summary.loc["exposure", "p"]),
    }


def _require_columns(data: pd.DataFrame, required: set[str]) -> None:
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if data.empty:
        raise ValueError("Input data must not be empty")


if __name__ == "__main__":
    raise SystemExit(main())
