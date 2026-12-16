"""Isolation Forest tests. Training rows are synthetic and are not real anomalies."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.evaluation import assert_split_integrity, evaluate_frame
from analysis.isolation_forest import (
    MODEL_A,
    MODEL_B,
    InsufficientDataError,
    ModelLoadError,
    chronological_split,
    eligible_mask,
    load_artifact,
    save_artifact,
    unusualness_scores,
)

START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def test_eligibility_keeps_rule_flags_and_drops_invalid_rows() -> None:
    normal = _fleet()
    flagged = _point("fast", START, altitude=10000, speed=250, vertical=6500)
    grounded = _point("ground", START, on_ground=True, altitude=None, speed=5, vertical=None)
    broken = _point("bad", START, latitude=0, longitude=0)
    stale_clock = _point("clock", START, age=-5)
    missing_rate = _point("norate", START, vertical=None)
    frame = pd.concat([normal, pd.DataFrame([flagged, grounded, broken, stale_clock, missing_rate])], ignore_index=True)

    mask = eligible_mask(frame, MODEL_A)
    by_icao = frame["icao24"]
    assert bool(mask.loc[by_icao.eq("fast")].iloc[0])
    assert not bool(mask.loc[by_icao.eq("ground")].iloc[0])
    assert not bool(mask.loc[by_icao.eq("bad")].iloc[0])
    assert not bool(mask.loc[by_icao.eq("clock")].iloc[0])
    assert not bool(mask.loc[by_icao.eq("norate")].iloc[0])
    sea_level = _point("low", START, altitude=-250)
    assert bool(eligible_mask(pd.DataFrame([sea_level]), MODEL_A).iloc[0])


def test_model_b_requires_context_features_that_model_a_can_omit() -> None:
    row = _point("nocontext", START, latitude=None, longitude=None, age=None)
    frame = pd.DataFrame([row])
    assert bool(eligible_mask(frame, MODEL_A).iloc[0])
    assert not bool(eligible_mask(frame, MODEL_B).iloc[0])


def test_chronological_split_does_not_share_a_snapshot() -> None:
    frame = _fleet()
    labels = chronological_split(frame)
    assert_split_integrity(labels, frame["observed_at"])
    counts = labels.value_counts()
    assert set(counts.index) == {"train", "validation", "test"}
    assert counts["train"] > counts["validation"]
    assert counts["test"] > 0


def test_training_does_not_learn_the_test_outlier_and_scores_are_reproducible(tmp_path) -> None:
    frame = _fleet()
    outlier_time = frame["observed_at"].max()
    outlier = _point("outlier", outlier_time, altitude=250000, speed=900, vertical=20000)
    frame = pd.concat([frame, pd.DataFrame([outlier])], ignore_index=True)
    first = evaluate_frame(frame, dataset_modified_at="2026-12-15T13:10:55+00:00")
    second = evaluate_frame(frame, dataset_modified_at="2026-12-15T13:10:55+00:00")

    assert_split_integrity(first.split_labels, frame["observed_at"])
    train_altitudes = first.observations.loc[
        first.split_labels.eq("train") & eligible_mask(first.observations, MODEL_A),
        "altitude_ft",
    ]
    assert first.artifacts[MODEL_A].scaler.mean_[0] == pytest.approx(float(train_altitudes.mean()))
    assert float(train_altitudes.max()) < 100000
    outlier_score = first.observations.loc[first.observations["icao24"].eq("outlier"), "score_measurement"].iloc[0]
    ordinary = first.observations.loc[
        first.split_labels.eq("test") & first.observations["icao24"].ne("outlier"),
        "score_measurement",
    ].median()
    assert outlier_score > ordinary
    assert np.allclose(
        first.observations["score_measurement"].to_numpy(dtype=float),
        second.observations["score_measurement"].to_numpy(dtype=float),
        equal_nan=True,
    )
    frozen = first.sensitivity.loc[
        first.sensitivity["model"].eq(MODEL_A)
        & first.sensitivity["split"].eq("test")
        & first.sensitivity["frozen_cutoff"]
    ]
    assert float(frozen["top_fraction"].iloc[0]) == 0.01
    assert set(first.sensitivity["top_fraction"]) == {0.005, 0.01, 0.02}

    path = save_artifact(first.artifacts[MODEL_A], tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        loaded = load_artifact(path)
    assert not any("Setting the shape" in str(item.message) for item in caught)
    reloaded = unusualness_scores(loaded, first.observations)
    assert np.allclose(
        reloaded.to_numpy(dtype=float),
        first.observations["score_measurement"].to_numpy(dtype=float),
        equal_nan=True,
    )
    sidecar = path.with_name(path.stem + ".metadata.json")
    sidecar.write_text(sidecar.read_text(encoding="utf-8").replace("measurement", "unknown"), encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_artifact(path)
    sidecar.unlink()
    with pytest.raises(ModelLoadError):
        load_artifact(path)


def test_empty_and_short_datasets_are_refused() -> None:
    assert evaluate_empty_flags()
    with pytest.raises(InsufficientDataError):
        evaluate_frame(pd.DataFrame())
    with pytest.raises(InsufficientDataError):
        evaluate_frame(_fleet().iloc[:10].copy())


def test_held_out_window_stays_inside_the_saved_test_interval() -> None:
    from analysis.inference import held_out_summary

    frame = _fleet()
    evaluation = evaluate_frame(frame, dataset_modified_at="synthetic")
    observations = evaluation.observations.copy()
    observations["eligible_measurement"] = eligible_mask(observations, MODEL_A)
    metadata = {"measurement": evaluation.artifacts[MODEL_A].metadata}
    summary = held_out_summary(observations, metadata, MODEL_A)
    assert summary is not None
    stamps = pd.to_datetime(observations["observed_at"], utc=True)
    in_window = stamps.ge(summary["test_start"]) & stamps.le(summary["test_end"])
    eligible = observations.loc[in_window, "eligible_measurement"].fillna(False).astype(bool)
    flagged = observations.loc[in_window, "model_flag_measurement"].fillna(False).astype(bool)
    assert summary["eligible_rows"] == int(eligible.sum())
    assert summary["model_flags"] == int((eligible & flagged).sum())
    assert summary["rows_before_window"] == int(stamps.lt(summary["test_start"]).sum())
    assert int(summary["rows_before_window"]) > 0
    train_stamps = stamps.loc[evaluation.split_labels.eq("train")]
    assert train_stamps.max() < pd.Timestamp(summary["test_start"])


def test_committed_experiment_record_keeps_the_december_15_configuration() -> None:
    text = (Path(__file__).resolve().parents[1] / "docs" / "anomaly_evaluation.md").read_text(encoding="utf-8")
    assert "2026-12-15T13:10:55+00:00" in text
    assert "joblib 1.5.3" in text
    assert "0.12756239362247127" in text
    assert "0.09181095356281012" in text
    assert "Held-out" in text or "held-out" in text


def test_inference_distinguishes_a_missing_model_from_a_bad_schema(tmp_path) -> None:
    from analysis.inference import build_analysis_frame
    from analysis.isolation_forest import fit_isolation_forest, save_artifact

    artifact = fit_isolation_forest(
        _fleet().iloc[:80].copy(),
        MODEL_A,
        metadata={"score_threshold": 1.0, "dataset_modified_at": "synthetic"},
    )
    save_artifact(artifact, tmp_path)
    incompatible = build_analysis_frame(pd.DataFrame({"icao24": ["abc"]}), tmp_path)
    assert "incompatible schema" in str(incompatible["messages"][MODEL_A])
    unavailable = build_analysis_frame(_fleet().iloc[:5].copy(), tmp_path / "empty")
    assert unavailable["messages"][MODEL_A] == "unavailable"
    assert unavailable["messages"][MODEL_B] == "unavailable"


def test_model_b_context_columns_are_not_identifiers() -> None:
    features = first_features()
    assert "icao24" not in features
    assert "callsign" not in features
    assert "calculated_vertical_rate_fpm" not in features


def evaluate_empty_flags() -> bool:
    result_flags = __import__("analysis.anomaly_detector", fromlist=["detect_anomalies"]).detect_anomalies(
        pd.DataFrame()
    )
    return result_flags.flags.empty and result_flags.missing.empty


def first_features() -> tuple[str, ...]:
    from analysis.isolation_forest import feature_names

    return feature_names(MODEL_A) + feature_names(MODEL_B)


def _fleet() -> pd.DataFrame:
    rows = []
    for hour in range(30):
        moment = START + timedelta(hours=hour)
        for item in range(24):
            rows.append(
                _point(
                    f"ac{hour:02d}{item:02d}",
                    moment,
                    altitude=5000 + item * 800,
                    speed=120 + item * 8,
                    vertical=(item - 12) * 40,
                    latitude=26.40 + (item % 5) * 0.08,
                    longitude=-80.70 + (item % 4) * 0.12,
                    age=float(item % 7),
                )
            )
    return pd.DataFrame(rows)


def _point(
    icao: str,
    moment: datetime,
    *,
    altitude: float | None = 12000,
    speed: float | None = 220,
    vertical: float | None = 0,
    latitude: float | None = 26.6,
    longitude: float | None = -80.3,
    age: float | None = 1,
    on_ground: bool = False,
) -> dict[str, object]:
    position = None if age is None else moment - timedelta(seconds=age)
    return {
        "icao24": icao,
        "callsign": icao.upper(),
        "observed_at": moment,
        "position_at": position,
        "latitude": latitude,
        "longitude": longitude,
        "altitude_ft": altitude,
        "speed_knots": speed,
        "vertical_rate_fpm": vertical,
        "position_age_seconds": age,
        "on_ground": on_ground,
    }
