"""Fit both Isolation Forest configurations and compare them on one chronology.

The validation scores choose the cutoff. The test scores are evaluated after
that cutoff is stored. Nothing in this module calls Azure or OpenSky.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis.anomaly_detector import detect_anomalies
from analysis.isolation_forest import (
    MODEL_A,
    MODEL_B,
    SELECTED_TOP_FRACTION,
    TOP_FRACTIONS,
    chronological_split,
    dependency_versions,
    exclusion_counts,
    exclusion_reasons,
    fit_isolation_forest,
    threshold_from_scores,
    unusualness_scores,
)

MODEL_NAMES = (MODEL_A, MODEL_B)


@dataclass
class Evaluation:
    """Tables produced from one saved dataset."""

    dataset_modified_at: str | None
    split_labels: pd.Series
    artifacts: dict
    observations: pd.DataFrame
    flags: pd.DataFrame
    exclusions: pd.DataFrame
    score_summary: pd.DataFrame
    sensitivity: pd.DataFrame
    overlap: pd.DataFrame
    top_observations: pd.DataFrame
    correlations: pd.DataFrame
    rule_summary: pd.DataFrame


def evaluate_frame(frame: pd.DataFrame, *, dataset_modified_at: str | None = None) -> Evaluation:
    """Train on earlier snapshots, freeze a 1% validation cutoff, then score the test snapshots."""

    detection = detect_anomalies(frame)
    observations = detection.observations.copy()
    labels = chronological_split(observations)
    observations["split"] = labels
    versions = dependency_versions()
    artifacts = {}
    score_rows = []
    sensitivity_rows = []
    for model_name in MODEL_NAMES:
        train_rows = observations.loc[labels.eq("train")]
        artifact = fit_isolation_forest(
            train_rows,
            model_name,
            metadata={
                "dataset_modified_at": dataset_modified_at,
                "dependency_versions": versions,
                "training_start": _bound(train_rows, "min"),
                "training_end": _bound(train_rows, "max"),
                "validation_start": _bound(observations.loc[labels.eq("validation")], "min"),
                "validation_end": _bound(observations.loc[labels.eq("validation")], "max"),
                "test_start": _bound(observations.loc[labels.eq("test")], "min"),
                "test_end": _bound(observations.loc[labels.eq("test")], "max"),
                "selected_top_fraction": SELECTED_TOP_FRACTION,
            },
        )
        scores = unusualness_scores(artifact, observations)
        observations[f"score_{model_name}"] = scores
        validation_scores = scores.loc[labels.eq("validation")]
        thresholds = {
            fraction: threshold_from_scores(validation_scores, fraction) for fraction in TOP_FRACTIONS
        }
        # Freeze the operating cutoff from validation before any test flag is counted.
        frozen = thresholds[SELECTED_TOP_FRACTION]
        artifact.metadata["score_threshold"] = frozen
        artifact.metadata["validation_thresholds"] = {str(fraction): value for fraction, value in thresholds.items()}
        artifacts[model_name] = artifact
        observations[f"model_flag_{model_name}"] = scores.ge(frozen)
        for split_name in ("train", "validation", "test"):
            split_scores = scores.loc[labels.eq(split_name)].dropna()
            score_rows.append({"model": model_name, "split": split_name, **_distribution(split_scores)})
        for fraction, cutoff in thresholds.items():
            for split_name in ("validation", "test"):
                split_scores = scores.loc[labels.eq(split_name)].dropna()
                flagged = int(split_scores.ge(cutoff).sum())
                sensitivity_rows.append(
                    {
                        "model": model_name,
                        "split": split_name,
                        "top_fraction": fraction,
                        "threshold": cutoff,
                        "flagged_observations": flagged,
                        "scored_observations": int(len(split_scores)),
                        "flag_rate": flagged / len(split_scores) if len(split_scores) else np.nan,
                        "frozen_cutoff": fraction == SELECTED_TOP_FRACTION,
                    }
                )
    exclusions = pd.concat(
        [exclusion_counts(observations, model_name) for model_name in MODEL_NAMES],
        ignore_index=True,
    )
    return Evaluation(
        dataset_modified_at=dataset_modified_at,
        split_labels=labels,
        artifacts=artifacts,
        observations=observations,
        flags=detection.flags,
        exclusions=exclusions,
        score_summary=pd.DataFrame(score_rows),
        sensitivity=pd.DataFrame(sensitivity_rows),
        overlap=_overlap(observations, labels, detection.flags),
        top_observations=_top_observations(observations, labels, detection.flags),
        correlations=_correlations(observations, labels),
        rule_summary=_rule_summary(detection.flags),
    )


def assert_split_integrity(labels: pd.Series, stamps: pd.Series) -> None:
    """Raise when one snapshot time appears in two splits or the order is reversed."""

    working = pd.DataFrame({"split": labels, "observed_at": pd.to_datetime(stamps, utc=True)})
    working = working.dropna(subset=["observed_at"])
    counts = working.groupby("observed_at", sort=False)["split"].nunique()
    if int(counts.max()) > 1:
        raise AssertionError("A snapshot timestamp crosses a split boundary.")
    bounds = {
        name: (
            working.loc[working["split"].eq(name), "observed_at"].min(),
            working.loc[working["split"].eq(name), "observed_at"].max(),
        )
        for name in ("train", "validation", "test")
    }
    if not (bounds["train"][1] < bounds["validation"][0] < bounds["test"][0]):
        raise AssertionError("Split time ranges are not in chronological order.")


def _overlap(observations: pd.DataFrame, labels: pd.Series, flags: pd.DataFrame) -> pd.DataFrame:
    common = exclusion_reasons(observations, MODEL_A).eq("") & exclusion_reasons(observations, MODEL_B).eq("")
    test = observations.loc[common & labels.eq("test")].copy()
    if test.empty:
        return pd.DataFrame()
    rule_ids = set(flags["observation_id"]) if not flags.empty else set()
    test["rule_flag"] = test["observation_id"].isin(rule_ids)
    rows = []
    model_a = test["model_flag_measurement"].fillna(False)
    model_b = test["model_flag_contextual"].fillna(False)
    rows.append(_overlap_row("model_a_and_model_b", model_a, model_b, len(test)))
    rows.append(_overlap_row("rules_and_model_a", test["rule_flag"], model_a, len(test)))
    rows.append(_overlap_row("rules_and_model_b", test["rule_flag"], model_b, len(test)))
    return pd.DataFrame(rows)


def _overlap_row(name: str, left: pd.Series, right: pd.Series, total: int) -> dict[str, object]:
    both = left & right
    return {
        "comparison": name,
        "common_test_observations": total,
        "left_only": int((left & ~right).sum()),
        "right_only": int((~left & right).sum()),
        "overlap": int(both.sum()),
        "neither": int((~left & ~right).sum()),
    }


def _top_observations(observations: pd.DataFrame, labels: pd.Series, flags: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "observation_id",
        "icao24",
        "callsign",
        "observed_at",
        "latitude",
        "longitude",
        "altitude_ft",
        "speed_knots",
        "vertical_rate_fpm",
        "position_age_seconds",
        "on_ground",
    ]
    pieces = []
    rule_ids = set(flags["observation_id"]) if not flags.empty else set()
    for model_name in MODEL_NAMES:
        score_column = f"score_{model_name}"
        ranked = observations.loc[labels.eq("test")].dropna(subset=[score_column])
        ranked = ranked.sort_values(score_column, ascending=False, kind="mergesort").head(15)
        chosen = ranked.loc[:, [column for column in columns if column in ranked.columns]].copy()
        chosen.insert(0, "model", model_name)
        chosen.insert(1, "rank", range(1, len(chosen) + 1))
        chosen["unusualness_score"] = ranked[score_column].to_numpy()
        chosen["rule_flag"] = chosen["observation_id"].isin(rule_ids)
        pieces.append(chosen)
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True)


def _correlations(observations: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    common = exclusion_reasons(observations, MODEL_A).eq("") & exclusion_reasons(observations, MODEL_B).eq("")
    test = observations.loc[common & labels.eq("test")]
    features = [
        "altitude_ft",
        "speed_knots",
        "vertical_rate_fpm",
        "latitude",
        "longitude",
        "position_age_seconds",
    ]
    rows = []
    for model_name in MODEL_NAMES:
        scores = pd.to_numeric(test[f"score_{model_name}"], errors="coerce")
        for feature in features:
            values = pd.to_numeric(test[feature], errors="coerce")
            paired = pd.DataFrame({"score": scores, "value": values}).dropna()
            coefficient = paired["score"].corr(paired["value"], method="spearman") if len(paired) > 2 else np.nan
            rows.append(
                {
                    "model": model_name,
                    "feature": feature,
                    "spearman_with_unusualness": coefficient,
                    "test_rows": int(len(paired)),
                }
            )
    return pd.DataFrame(rows)


def _rule_summary(flags: pd.DataFrame) -> pd.DataFrame:
    if flags.empty:
        return pd.DataFrame(columns=["rule_id", "category", "flags", "observations"])
    grouped = flags.groupby(["rule_id", "category"], dropna=False)
    return grouped.agg(flags=("observation_id", "size"), observations=("observation_id", "nunique")).reset_index()


def _distribution(scores: pd.Series) -> dict[str, float | int]:
    if scores.empty:
        return {"scored_observations": 0}
    quantiles = scores.quantile([0.01, 0.5, 0.95, 0.99])
    return {
        "scored_observations": int(len(scores)),
        "minimum": float(scores.min()),
        "median": float(quantiles.loc[0.5]),
        "p95": float(quantiles.loc[0.95]),
        "p99": float(quantiles.loc[0.99]),
        "maximum": float(scores.max()),
        "mean": float(scores.mean()),
    }


def _bound(frame: pd.DataFrame, which: str) -> str | None:
    if frame.empty or "observed_at" not in frame.columns:
        return None
    stamps = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce").dropna()
    if stamps.empty:
        return None
    value = stamps.min() if which == "min" else stamps.max()
    return pd.Timestamp(value).isoformat()
