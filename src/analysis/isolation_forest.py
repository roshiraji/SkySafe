"""Experimental Isolation Forest screens for airborne snapshots.

The displayed score is the negative of scikit-learn's ``decision_function``.
A higher score means the row is more unusual relative to the training rows.
The score is not a probability and it is not an emergency rating.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

MODEL_A = "measurement"
MODEL_B = "contextual"
RANDOM_SEED = 42
N_ESTIMATORS = 200
SELECTED_TOP_FRACTION = 0.01
TOP_FRACTIONS = (0.005, 0.01, 0.02)
MIN_TRAIN_ROWS = 20
SCORE_DIRECTION = "higher_is_more_unusual"

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    MODEL_A: ("altitude_ft", "speed_knots", "vertical_rate_fpm"),
    MODEL_B: (
        "altitude_ft",
        "speed_knots",
        "vertical_rate_fpm",
        "latitude",
        "longitude",
        "position_age_seconds",
    ),
}
FEATURE_UNITS = {
    "altitude_ft": "feet",
    "speed_knots": "knots",
    "vertical_rate_fpm": "feet per minute",
    "latitude": "degrees",
    "longitude": "degrees",
    "position_age_seconds": "seconds",
}

# One excluded row is counted under the first matching reason.
EXCLUSION_ORDER = (
    "not_airborne",
    "invalid_timestamp",
    "inconsistent_timestamp",
    "invalid_coordinates",
    "non_finite_feature",
    "missing_feature",
)


class InsufficientDataError(ValueError):
    """Raised when a split or a model fit does not have enough saved rows."""


class ModelLoadError(ValueError):
    """Raised when a saved model is missing, incompatible, or not trusted."""


@dataclass(frozen=True)
class TrainedArtifact:
    """A fitted forest, the scaler fit on its training rows, and metadata."""

    model_name: str
    model: IsolationForest
    scaler: StandardScaler
    metadata: dict[str, Any]

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(self.metadata["feature_names"])

    @property
    def threshold(self) -> float:
        return float(self.metadata["score_threshold"])


def feature_names(model_name: str) -> tuple[str, ...]:
    if model_name not in FEATURE_SETS:
        raise ValueError(f"Unknown model configuration: {model_name}")
    return FEATURE_SETS[model_name]


def exclusion_reasons(frame: pd.DataFrame, model_name: str) -> pd.Series:
    """Explain why a row is left out. An empty string means the row is eligible.

    Eligible rows are airborne, have a readable snapshot time, do not have a
    position time after that snapshot, have finite coordinates, and have a
    finite value for every feature in the selected configuration. Rule flags
    do not remove a row. A small negative altitude near sea level stays eligible.
    Missing on-ground altitude is not an airborne training row because the row
    is not airborne.
    """

    features = feature_names(model_name)
    index = frame.index
    reasons = pd.Series("", index=index, dtype="object")
    if frame.empty:
        return reasons

    on_ground = frame["on_ground"] if "on_ground" in frame.columns else pd.Series(pd.NA, index=index)
    airborne = on_ground.eq(False)
    reasons.loc[~airborne] = "not_airborne"

    observed = _timestamps(frame, "observed_at")
    invalid_time = observed.isna()
    reasons.loc[reasons.eq("") & invalid_time] = "invalid_timestamp"

    position = _timestamps(frame, "position_at")
    age = _numeric(frame, "position_age_seconds")
    inconsistent = (observed.notna() & position.notna() & position.gt(observed)) | age.lt(0).fillna(False)
    reasons.loc[reasons.eq("") & inconsistent] = "inconsistent_timestamp"

    latitude = _numeric(frame, "latitude")
    longitude = _numeric(frame, "longitude")
    invalid_coordinates = _invalid_coordinates(latitude, longitude)
    reasons.loc[reasons.eq("") & invalid_coordinates] = "invalid_coordinates"

    feature_frame = pd.DataFrame({name: _numeric(frame, name) for name in features})
    non_finite = pd.Series(False, index=index)
    missing = pd.Series(False, index=index)
    for name in features:
        values = feature_frame[name]
        array = values.to_numpy(dtype=float)
        non_finite = non_finite | (values.notna() & ~np.isfinite(array))
        missing = missing | values.isna()
    reasons.loc[reasons.eq("") & non_finite] = "non_finite_feature"
    reasons.loc[reasons.eq("") & missing] = "missing_feature"
    return reasons


def eligible_mask(frame: pd.DataFrame, model_name: str) -> pd.Series:
    return exclusion_reasons(frame, model_name).eq("")


def exclusion_counts(frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    reasons = exclusion_reasons(frame, model_name)
    rows = []
    for reason in EXCLUSION_ORDER:
        count = int(reasons.eq(reason).sum())
        rows.append({"model": model_name, "reason": reason, "observations": count})
    rows.append({"model": model_name, "reason": "eligible", "observations": int(reasons.eq("").sum())})
    return pd.DataFrame(rows)


def chronological_split(
    frame: pd.DataFrame,
    time_column: str = "observed_at",
) -> pd.Series:
    """Assign each row to train, validation, or test by snapshot time.

    Rows that share a snapshot timestamp stay in the same split. The unique
    timestamps are ordered and cut near 70%, 15%, and 15%. Each split keeps
    at least one timestamp.
    """

    if time_column not in frame.columns:
        raise InsufficientDataError(f"Cannot split without {time_column}.")
    stamps = pd.to_datetime(frame[time_column], utc=True, errors="coerce")
    unique = pd.Index(stamps.dropna().unique()).sort_values()
    if len(unique) < 3:
        raise InsufficientDataError("At least three distinct snapshot timestamps are required.")
    train_end, val_end = _split_ends(len(unique))
    labels = pd.Series(pd.NA, index=frame.index, dtype="object")
    labels.loc[stamps.isin(unique[:train_end])] = "train"
    labels.loc[stamps.isin(unique[train_end:val_end])] = "validation"
    labels.loc[stamps.isin(unique[val_end:])] = "test"
    return labels


def fit_isolation_forest(
    train_frame: pd.DataFrame,
    model_name: str,
    *,
    metadata: dict[str, Any],
) -> TrainedArtifact:
    """Fit the scaler and forest on the supplied training rows only."""

    features = feature_names(model_name)
    eligible = train_frame.loc[eligible_mask(train_frame, model_name), list(features)]
    if len(eligible) < MIN_TRAIN_ROWS:
        raise InsufficientDataError(
            f"{model_name} has {len(eligible)} eligible training rows. At least {MIN_TRAIN_ROWS} are required."
        )
    scaler = StandardScaler()
    transformed = scaler.fit_transform(eligible.to_numpy(dtype=float))
    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_SEED,
        contamination="auto",
        bootstrap=False,
        n_jobs=1,
    )
    model.fit(transformed)
    stored = dict(metadata)
    stored.update(
        {
            "model_name": model_name,
            "feature_names": list(features),
            "feature_units": {name: FEATURE_UNITS[name] for name in features},
            "random_seed": RANDOM_SEED,
            "n_estimators": N_ESTIMATORS,
            "contamination": "auto",
            "score_direction": SCORE_DIRECTION,
            "score_definition": "negative IsolationForest decision_function after StandardScaler",
            "training_observation_count": int(len(eligible)),
            "not_a_probability": True,
        }
    )
    return TrainedArtifact(model_name, model, scaler, stored)


def unusualness_scores(artifact: TrainedArtifact, frame: pd.DataFrame) -> pd.Series:
    """Score rows. Ineligible rows are missing. Higher means more unusual."""

    scores = pd.Series(np.nan, index=frame.index, dtype="float64")
    mask = eligible_mask(frame, artifact.model_name)
    if not mask.any():
        return scores
    values = frame.loc[mask, list(artifact.feature_names)].to_numpy(dtype=float)
    transformed = artifact.scaler.transform(values)
    # decision_function is higher for rows that look like the training data.
    scores.loc[mask] = -artifact.model.decision_function(transformed)
    return scores


def threshold_from_scores(scores: pd.Series, top_fraction: float) -> float:
    """Return the cutoff for the most unusual ``top_fraction`` of finite scores.

    A row is flagged when its score is greater than or equal to this cutoff.
    Ties at the cutoff can make the flagged share slightly larger than requested.
    """

    if not 0 < top_fraction < 1:
        raise ValueError("top_fraction must be between 0 and 1.")
    valid = pd.to_numeric(scores, errors="coerce").dropna()
    if valid.empty:
        raise InsufficientDataError("Cannot choose a threshold without validation scores.")
    return float(np.quantile(valid.to_numpy(dtype=float), 1 - top_fraction))


def save_artifact(artifact: TrainedArtifact, directory: Path) -> Path:
    """Write the model and a JSON metadata file. The JSON is read before loading."""

    import joblib

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"{artifact.model_name}.joblib"
    meta_path = directory / f"{artifact.model_name}.metadata.json"
    meta_path.write_text(json.dumps(artifact.metadata, indent=2, default=_json_default), encoding="utf-8")
    joblib.dump(
        {"model": artifact.model, "scaler": artifact.scaler, "metadata": artifact.metadata},
        model_path,
    )
    return model_path


def load_artifact(path: Path) -> TrainedArtifact:
    """Load a model written by ``save_artifact``.

    The metadata JSON is read first. A file without that sidecar, with a
    different feature list, or with an object that is not an IsolationForest
    is refused. This loader is for artifacts produced by the local training
    command. It is not a general unpickler for files from other sources.
    """

    import joblib

    path = Path(path)
    meta_path = path.with_name(path.stem + ".metadata.json")
    if not meta_path.is_file():
        raise ModelLoadError(f"Refusing to load {path.name} without a metadata sidecar.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    _validate_metadata(metadata)
    # joblib 1.6 reads the stored arrays with reshape. joblib 1.5.3 assigns
    # array.shape and NumPy 2.5 warns once for every array in the file.
    payload = joblib.load(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), IsolationForest):
        raise ModelLoadError(f"{path.name} did not contain an IsolationForest artifact.")
    if not isinstance(payload.get("scaler"), StandardScaler):
        raise ModelLoadError(f"{path.name} did not contain the training scaler.")
    embedded = payload.get("metadata")
    if not isinstance(embedded, dict) or embedded.get("feature_names") != metadata.get("feature_names"):
        raise ModelLoadError(f"{path.name} metadata does not match the sidecar.")
    if embedded.get("score_direction") != SCORE_DIRECTION:
        raise ModelLoadError(f"{path.name} uses an unsupported score direction.")
    return TrainedArtifact(str(metadata["model_name"]), payload["model"], payload["scaler"], metadata)


def dependency_versions() -> dict[str, str]:
    import importlib.metadata as importlib_metadata

    versions = {}
    for package in ("scikit-learn", "numpy", "pandas", "joblib", "scipy"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def _validate_metadata(metadata: object) -> None:
    if not isinstance(metadata, dict):
        raise ModelLoadError("Model metadata is not a JSON object.")
    name = metadata.get("model_name")
    if name not in FEATURE_SETS:
        raise ModelLoadError("Model metadata names an unknown feature configuration.")
    if list(metadata.get("feature_names", [])) != list(FEATURE_SETS[name]):
        raise ModelLoadError("Model features do not match this version of SkySafe.")
    if metadata.get("score_direction") != SCORE_DIRECTION:
        raise ModelLoadError("Model score direction is not supported.")
    if "score_threshold" not in metadata:
        raise ModelLoadError("Model metadata has no frozen score threshold.")


def _split_ends(count: int) -> tuple[int, int]:
    train_end = int(round(count * 0.70))
    val_end = int(round(count * 0.85))
    train_end = min(max(train_end, 1), count - 2)
    val_end = min(max(val_end, train_end + 1), count - 1)
    return train_end, val_end


def _invalid_coordinates(latitude: pd.Series, longitude: pd.Series) -> pd.Series:
    lat = latitude.to_numpy(dtype=float)
    lon = longitude.to_numpy(dtype=float)
    lat_bad = latitude.notna() & pd.Series(~np.isfinite(lat) | (np.abs(lat) > 90), index=latitude.index)
    lon_bad = longitude.notna() & pd.Series(~np.isfinite(lon) | (np.abs(lon) > 180), index=longitude.index)
    zero = latitude.eq(0) & longitude.eq(0)
    return (lat_bad | lon_bad | zero).fillna(False)


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _timestamps(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    return pd.to_datetime(frame[column], utc=True, errors="coerce")


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        stamp = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc).isoformat()
    if isinstance(value, pd.Timestamp):
        return _json_default(value.to_pydatetime())
    raise TypeError(f"Cannot write {type(value).__name__} to model metadata.")
