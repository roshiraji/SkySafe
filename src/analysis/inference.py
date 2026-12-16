"""Score a saved table with rules and any already-trained local models.

This module does not fit a model. Training is `scripts/train_anomaly_models.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis.anomaly_detector import detect_anomalies
from analysis.isolation_forest import (
    MODEL_A,
    MODEL_B,
    ModelLoadError,
    exclusion_reasons,
    feature_names,
    load_artifact,
    unusualness_scores,
)

MODEL_NAMES = (MODEL_A, MODEL_B)


def build_analysis_frame(frame: pd.DataFrame, model_directory: Path) -> dict[str, object]:
    """Return rule flags, model scores, and a load message for each saved model."""

    detection = detect_anomalies(frame)
    observations = detection.observations.copy()
    observations = _attach_rules(observations, detection.flags)
    messages: dict[str, str | None] = {}
    metadata: dict[str, dict[str, object]] = {}
    directory = Path(model_directory)
    for model_name in MODEL_NAMES:
        score_column = f"score_{model_name}"
        observations[f"eligible_{model_name}"] = False
        observations[f"exclusion_{model_name}"] = ""
        observations[score_column] = np.nan
        observations[f"model_flag_{model_name}"] = False
        path = directory / f"{model_name}.joblib"
        if not path.is_file():
            messages[model_name] = "unavailable"
            continue
        missing = [name for name in ("on_ground", "observed_at", *feature_names(model_name)) if name not in observations.columns]
        if missing:
            messages[model_name] = "incompatible schema: missing " + ", ".join(missing)
            continue
        try:
            artifact = load_artifact(path)
        except (ModelLoadError, OSError, ValueError) as exc:
            messages[model_name] = str(exc)
            continue
        reasons = exclusion_reasons(observations, model_name)
        observations[f"eligible_{model_name}"] = reasons.eq("")
        observations[f"exclusion_{model_name}"] = reasons
        scores = unusualness_scores(artifact, observations)
        observations[score_column] = scores
        observations[f"model_flag_{model_name}"] = scores.ge(artifact.threshold).fillna(False)
        messages[model_name] = None
        metadata[model_name] = dict(artifact.metadata)
    return {
        "table": observations,
        "flags": detection.flags,
        "missing": detection.missing,
        "messages": messages,
        "metadata": metadata,
    }


def held_out_summary(table: pd.DataFrame, metadata: dict, model_name: str) -> dict[str, object] | None:
    """Count flags inside the saved model's frozen test window.

    The window is the closed interval from the first test snapshot to the last
    one stored in the model metadata. Rows outside that interval stay in the
    full-table counts and are not part of this summary.
    """

    details = metadata.get(model_name) if isinstance(metadata, dict) else None
    if not isinstance(details, dict) or "observed_at" not in table.columns:
        return None
    start = pd.to_datetime(details.get("test_start"), utc=True, errors="coerce")
    end = pd.to_datetime(details.get("test_end"), utc=True, errors="coerce")
    if pd.isna(start) or pd.isna(end):
        return None
    stamps = pd.to_datetime(table["observed_at"], utc=True, errors="coerce")
    in_window = stamps.ge(start) & stamps.le(end)
    held = table.loc[in_window]
    eligible_column = f"eligible_{model_name}"
    flag_column = f"model_flag_{model_name}"
    if eligible_column in held.columns:
        eligible = held[eligible_column].fillna(False).astype(bool)
    else:
        eligible = pd.Series(False, index=held.index)
    if flag_column in held.columns:
        flagged = held[flag_column].fillna(False).astype(bool) & eligible
    else:
        flagged = pd.Series(False, index=held.index)
    return {
        "test_start": start.isoformat(),
        "test_end": end.isoformat(),
        "window_rows": int(in_window.sum()),
        "eligible_rows": int(eligible.sum()),
        "model_flags": int(flagged.sum()),
        "rows_before_window": int(stamps.lt(start).sum()),
        "rows_after_window": int(stamps.gt(end).sum()),
        "undated_rows": int(stamps.isna().sum()),
    }


def detection_label(row: pd.Series, model_name: str) -> str:
    """Label a row for the selected model. Overlap requires both methods to be eligible."""

    rule = bool(row.get("rule_flag"))
    eligible = bool(row.get(f"eligible_{model_name}"))
    model = bool(row.get(f"model_flag_{model_name}")) and eligible
    if not eligible:
        return "Rule only" if rule else "Not model eligible"
    if rule and model:
        return "Overlap"
    if rule:
        return "Rule only"
    if model:
        return "Model only"
    return "No flag"


def _attach_rules(observations: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    prepared = observations.copy()
    if flags.empty:
        prepared["rule_ids"] = ""
        prepared["rule_categories"] = ""
        prepared["rule_explanation"] = ""
        prepared["rule_flag"] = False
        return prepared
    working = flags.copy()
    working["_sentence"] = [
        _rule_sentence(explanation, observed, threshold, units)
        for explanation, observed, threshold, units in zip(
            working.get("explanation", pd.Series("", index=working.index)),
            working.get("observed_value", pd.Series(np.nan, index=working.index)),
            working.get("threshold", pd.Series(np.nan, index=working.index)),
            working.get("units", pd.Series("", index=working.index)),
            strict=False,
        )
    ]
    grouped = working.groupby("observation_id", sort=False)
    rule_ids = grouped["rule_id"].agg(lambda values: "; ".join(values.astype(str)))
    categories = grouped["category"].agg(lambda values: "; ".join(dict.fromkeys(values.astype(str))))
    explanations = grouped["_sentence"].agg(lambda values: " ".join(str(value) for value in values if str(value).strip()))
    prepared["rule_ids"] = prepared["observation_id"].map(rule_ids).fillna("")
    prepared["rule_categories"] = prepared["observation_id"].map(categories).fillna("")
    prepared["rule_explanation"] = prepared["observation_id"].map(explanations).fillna("")
    prepared["rule_flag"] = prepared["observation_id"].isin(set(working["observation_id"]))
    return prepared


def _rule_sentence(explanation: object, observed: object, threshold: object, units: object) -> str:
    unit_text = "" if units is None or (isinstance(units, float) and pd.isna(units)) else str(units)
    return (
        f"{explanation} "
        f"Observed {_quantity(observed, unit_text)}. "
        f"Threshold {_quantity(threshold, unit_text)}."
    )


def _quantity(value: object, units: str) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "unavailable"
    text = f"{float(number):,.1f}"
    return f"{text} {units}".strip()
