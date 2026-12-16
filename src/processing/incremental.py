"""Merge new OpenSky snapshots into an existing processed table.

The scheduled job publishes this table. It does not call OpenSky. Unit
conversion and the 60-second vertical-rate rule stay in
``aircraft_processor``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from processing.aircraft_processor import (
    calculate_trajectory_changes,
    records_from_snapshot,
    transform_aircraft_frame,
)

SOURCE_COLUMN = "source_snapshot"
TRAJECTORY_COLUMNS = (
    "time_delta_seconds",
    "altitude_change_ft",
    "speed_change_knots",
    "calculated_vertical_rate_fpm",
)
MANIFEST_SCHEMA = 1
POINTER_SCHEMA = 1
BOOTSTRAP_SCHEMA = 1
# The committed version and the one immediately before it.
RETAINED_VERSIONS = 2
POINTER_BLOB = "current.json"
# Private checkpoint while current.json is absent. Dashboard and training
# readers do not open this blob.
BOOTSTRAP_BLOB = "bootstrap.json"
BOOTSTRAP_PREFIX = "bootstrap/"


@dataclass
class Manifest:
    """Snapshots whose bytes were applied, keyed by blob name."""

    snapshots: dict[str, dict[str, object]] = field(default_factory=dict)

    def etag_for(self, name: str) -> str | None:
        entry = self.snapshots.get(name)
        if entry is None:
            return None
        etag = entry.get("etag")
        return None if etag is None else str(etag)

    def names(self) -> list[str]:
        return sorted(self.snapshots)


def empty_manifest() -> Manifest:
    return Manifest()


def manifest_document(manifest: Manifest, version_id: str) -> dict[str, object]:
    """JSON document stored beside the versioned Parquet file."""

    snapshots = []
    for name in manifest.names():
        entry = manifest.snapshots[name]
        snapshots.append(
            {
                "name": name,
                "etag": entry.get("etag"),
                "observations": int(entry.get("observations", 0)),
                "empty": bool(entry.get("empty", False)),
            }
        )
    return {
        "schema": MANIFEST_SCHEMA,
        "version_id": version_id,
        "snapshots": snapshots,
    }


def manifest_from_document(payload: object) -> Manifest:
    """Read a manifest document. Raises ValueError when the shape is wrong."""

    if not isinstance(payload, dict) or payload.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("Processed manifest is missing schema version 1.")
    raw_snapshots = payload.get("snapshots")
    if not isinstance(raw_snapshots, list):
        raise ValueError("Processed manifest has no snapshot list.")
    snapshots: dict[str, dict[str, object]] = {}
    for item in raw_snapshots:
        if not isinstance(item, dict) or not item.get("name"):
            raise ValueError("Processed manifest has a snapshot without a name.")
        name = str(item["name"])
        snapshots[name] = {
            "etag": "" if item.get("etag") is None else str(item.get("etag")),
            "observations": int(item.get("observations") or 0),
            "empty": bool(item.get("empty", False)),
        }
    return Manifest(snapshots)


def pointer_document(
    *,
    version_id: str,
    parquet_blob: str,
    manifest_blob: str,
    previous_version_id: str | None,
    observation_count: int,
    snapshot_count: int,
    published_at: str,
) -> dict[str, object]:
    return {
        "schema": POINTER_SCHEMA,
        "version_id": version_id,
        "parquet_blob": parquet_blob,
        "manifest_blob": manifest_blob,
        "previous_version_id": previous_version_id,
        "observation_count": observation_count,
        "snapshot_count": snapshot_count,
        "published_at": published_at,
    }


def pointer_from_document(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict) or payload.get("schema") != POINTER_SCHEMA:
        raise ValueError("current.json is not a dataset pointer.")
    parquet_blob = payload.get("parquet_blob")
    manifest_blob = payload.get("manifest_blob")
    version_id = payload.get("version_id")
    if not isinstance(parquet_blob, str) or not parquet_blob.strip():
        raise ValueError("current.json has no parquet_blob.")
    if not isinstance(manifest_blob, str) or not manifest_blob.strip():
        raise ValueError("current.json has no manifest_blob.")
    if not isinstance(version_id, str) or not version_id.strip():
        raise ValueError("current.json has no version_id.")
    previous = payload.get("previous_version_id")
    if previous is not None and not isinstance(previous, str):
        raise ValueError("current.json previous_version_id is not a string.")
    return payload


def version_parquet_blob(version_id: str) -> str:
    return f"versions/{version_id}/aircraft.parquet"


def version_manifest_blob(version_id: str) -> str:
    return f"versions/{version_id}/manifest.json"


def bootstrap_parquet_blob(version_id: str) -> str:
    return f"bootstrap/versions/{version_id}/aircraft.parquet"


def bootstrap_manifest_blob(version_id: str) -> str:
    return f"bootstrap/versions/{version_id}/manifest.json"


def bootstrap_document(
    *,
    version_id: str,
    parquet_blob: str,
    manifest_blob: str,
    previous_version_id: str | None,
    observation_count: int,
    snapshot_count: int,
    updated_at: str,
    pending_snapshot_count: int,
) -> dict[str, object]:
    """Checkpoint written while the raw archive is still incomplete.

    Readers of the dashboard and the training command do not use this document.
    """

    return {
        "schema": BOOTSTRAP_SCHEMA,
        "version_id": version_id,
        "parquet_blob": parquet_blob,
        "manifest_blob": manifest_blob,
        "previous_version_id": previous_version_id,
        "observation_count": observation_count,
        "snapshot_count": snapshot_count,
        "updated_at": updated_at,
        "pending_snapshot_count": pending_snapshot_count,
    }


def bootstrap_from_document(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict) or payload.get("schema") != BOOTSTRAP_SCHEMA:
        raise ValueError("bootstrap.json is not a bootstrap checkpoint.")
    for key in ("parquet_blob", "manifest_blob", "version_id"):
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"bootstrap.json has no {key}.")
    previous = payload.get("previous_version_id")
    if previous is not None and not isinstance(previous, str):
        raise ValueError("bootstrap.json previous_version_id is not a string.")
    return payload


def dumps_document(payload: dict[str, object]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def frame_from_snapshot(name: str, payload: dict) -> pd.DataFrame:
    """Transform one snapshot and stamp every row with its blob name."""

    records = records_from_snapshot(payload)
    if not records:
        return pd.DataFrame(columns=[SOURCE_COLUMN])
    stamped = []
    for record in records:
        row = dict(record)
        row[SOURCE_COLUMN] = name
        stamped.append(row)
    return transform_aircraft_frame(pd.DataFrame(stamped))


def apply_updates(
    existing: pd.DataFrame,
    manifest: Manifest,
    updates: list[tuple[str, str, pd.DataFrame, bool]],
) -> tuple[pd.DataFrame, Manifest]:
    """Replace rows for each updated snapshot and recompute affected aircraft.

    ``updates`` items are ``(snapshot name, etag, transformed frame, empty)``.
    An empty snapshot is recorded and adds no rows. A changed etag removes the
    previous rows for that snapshot name before the new rows are added.
    Observations from other snapshots are not dropped when the position matches.
    """

    updated = Manifest(dict(manifest.snapshots))
    working = existing.copy() if not existing.empty else existing.iloc[0:0].copy()
    removed_aircraft: set[str] = set()
    added_aircraft: set[str] = set()
    added_frames: list[pd.DataFrame] = []

    for name, etag, frame, empty in updates:
        if SOURCE_COLUMN in working.columns and not working.empty:
            matched = working[SOURCE_COLUMN].astype("string").eq(name)
            if matched.any():
                removed_aircraft.update(
                    working.loc[matched, "icao24"].dropna().astype(str).unique().tolist()
                )
                working = working.loc[~matched].copy()
        observations = 0 if empty or frame.empty else len(frame)
        if not empty and not frame.empty:
            stamped = frame.copy()
            stamped[SOURCE_COLUMN] = name
            added_frames.append(stamped)
            if "icao24" in stamped.columns:
                added_aircraft.update(stamped["icao24"].dropna().astype(str).unique().tolist())
        updated.snapshots[name] = {
            "etag": etag,
            "observations": observations,
            "empty": empty or observations == 0,
        }

    if added_frames:
        working = _align_concat([working, *added_frames])
    affected = removed_aircraft | added_aircraft
    if affected and not working.empty and "icao24" in working.columns:
        working = _recompute_affected(working, affected)
    elif not working.empty and "icao24" in working.columns and "position_at" in working.columns:
        working = working.sort_values(["icao24", "position_at"], kind="mergesort").reset_index(drop=True)
    return working, updated


def rebuild_frame(snapshots: list[tuple[str, str, pd.DataFrame, bool]]) -> pd.DataFrame:
    """Apply every snapshot once, in order, starting from an empty table."""

    frame, _manifest = apply_updates(pd.DataFrame(), empty_manifest(), snapshots)
    return frame


# Columns the dashboard and the saved anomaly models read. Extra columns are
# allowed. source_snapshot is not a model feature. These names match
# dashboard.LATEST_TABLE_COLUMNS, CHANGE_COLUMNS, and the Isolation Forest
# feature sets. This module does not import the model code.
PROMOTED_COLUMNS = (
    "icao24",
    "callsign",
    "origin_country",
    "latitude",
    "longitude",
    "altitude_ft",
    "baro_altitude",
    "speed_knots",
    "velocity",
    "vertical_rate_fpm",
    "vertical_rate",
    "on_ground",
    "observed_at",
    "position_at",
    "position_age_seconds",
    "time_delta_seconds",
    "altitude_change_ft",
    "speed_change_knots",
    "calculated_vertical_rate_fpm",
    "source_snapshot",
)
NUMERIC_COLUMNS = (
    "latitude",
    "longitude",
    "altitude_ft",
    "baro_altitude",
    "speed_knots",
    "velocity",
    "vertical_rate_fpm",
    "vertical_rate",
    "position_age_seconds",
    "time_delta_seconds",
    "altitude_change_ft",
    "speed_change_knots",
    "calculated_vertical_rate_fpm",
)
MODEL_FEATURE_COLUMNS = (
    "altitude_ft",
    "speed_knots",
    "vertical_rate_fpm",
    "latitude",
    "longitude",
    "position_age_seconds",
    "on_ground",
    "observed_at",
)


@dataclass(frozen=True)
class PromotionCheck:
    """Facts confirmed before current.json may be created."""

    observation_count: int
    snapshot_count: int
    aircraft_count: int
    earliest_observed_at: str | None
    latest_observed_at: str | None


def archive_matches_manifest(entries: list[tuple[str, str]], manifest: Manifest) -> bool:
    """True when every listed blob is in the manifest with the same ETag."""

    listed = {name: etag for name, etag in entries}
    if set(listed) != set(manifest.snapshots):
        return False
    return all(manifest.etag_for(name) == etag for name, etag in listed.items())


def validate_promoted_dataset(
    frame: pd.DataFrame,
    manifest: Manifest,
    entries: list[tuple[str, str]],
) -> PromotionCheck:
    """Check a completed bootstrap table before it becomes the committed dataset.

    The observation count is not compared with the legacy ``aircraft.parquet``
    row count. Positions that match across snapshots stay as separate rows.
    """

    if not archive_matches_manifest(entries, manifest):
        raise ValueError(
            "Bootstrap manifest does not match the raw archive listing. "
            "current.json was not updated."
        )
    counted = sum(int(entry.get("observations", 0)) for entry in manifest.snapshots.values())
    if counted != len(frame):
        raise ValueError(
            "Manifest observation counts do not add up to the Parquet row count. "
            "current.json was not updated."
        )
    if frame.empty:
        if counted != 0:
            raise ValueError("The Parquet file is empty but the manifest records observations.")
        return PromotionCheck(0, len(manifest.names()), 0, None, None)

    missing = [column for column in PROMOTED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Promoted dataset is missing columns: " + ", ".join(missing) + ". current.json was not updated."
        )
    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"{column} is not numeric. current.json was not updated.")
    for column in ("observed_at", "position_at"):
        if not pd.api.types.is_datetime64_any_dtype(frame[column]):
            raise ValueError(f"{column} is not a timestamp. current.json was not updated.")
    if not _is_boolish(frame["on_ground"]):
        raise ValueError("on_ground is not boolean. current.json was not updated.")
    for column in ("icao24", "source_snapshot"):
        if pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError(f"{column} is not text. current.json was not updated.")

    labels = frame["source_snapshot"].astype("string")
    unknown = set(labels.dropna().astype(str)) - set(manifest.names())
    if unknown:
        raise ValueError(
            "The Parquet file contains snapshots that are not in the manifest. "
            "current.json was not updated."
        )
    observed_counts = labels.value_counts()
    for name, entry in manifest.snapshots.items():
        expected = int(entry.get("observations", 0))
        actual = int(observed_counts.get(name, 0))
        if actual != expected:
            raise ValueError(
                f"Snapshot {name} has {actual} rows and the manifest records {expected}. "
                "current.json was not updated."
            )

    stamps = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
    if stamps.notna().sum() == 0:
        raise ValueError("The dataset has no observation timestamps. current.json was not updated.")
    earliest = stamps.min()
    latest = stamps.max()
    if earliest > latest:
        raise ValueError("The earliest observation is after the latest observation.")

    _check_coordinates(frame)
    _check_finite_measurements(frame)
    aircraft_count = _check_aircraft_histories(frame)
    return PromotionCheck(
        len(frame),
        len(manifest.names()),
        aircraft_count,
        earliest.isoformat(),
        latest.isoformat(),
    )


def _is_boolish(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return True
    values = series.dropna()
    if values.empty:
        return True
    return bool(values.map(lambda value: isinstance(value, (bool, int)) and value in {True, False, 0, 1}).all())


def _check_coordinates(frame: pd.DataFrame) -> None:
    latitude = pd.to_numeric(frame["latitude"], errors="coerce")
    longitude = pd.to_numeric(frame["longitude"], errors="coerce")
    if ((latitude.notna()) & ((latitude < -90) | (latitude > 90))).any():
        raise ValueError("A latitude is outside -90 to 90. current.json was not updated.")
    if ((longitude.notna()) & ((longitude < -180) | (longitude > 180))).any():
        raise ValueError("A longitude is outside -180 to 180. current.json was not updated.")


def _check_finite_measurements(frame: pd.DataFrame) -> None:
    for column in ("altitude_ft", "speed_knots", "vertical_rate_fpm", "baro_altitude", "velocity"):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"{column} has a non-finite value. current.json was not updated.")


def _check_aircraft_histories(frame: pd.DataFrame) -> int:
    """Check every aircraft history, including the busiest one."""

    identities = frame["icao24"].dropna().astype(str)
    if identities.empty:
        raise ValueError("The dataset has observations but no aircraft identity.")
    ordered = frame.sort_values(["icao24", "position_at"], kind="mergesort")
    for icao24, group in ordered.groupby("icao24", sort=False):
        group = group.sort_values("position_at", kind="mergesort")
        computed = pd.to_datetime(group["position_at"], utc=True, errors="coerce").diff().dt.total_seconds()
        stored = pd.to_numeric(group["time_delta_seconds"], errors="coerce")
        both_missing = computed.isna() & stored.isna()
        delta = (computed - stored).abs()
        if (~both_missing & (computed.isna() | stored.isna() | delta.gt(1e-3))).any():
            raise ValueError(
                f"Aircraft {icao24} has a time gap that does not match its stored history. "
                "current.json was not updated."
            )
        rate = pd.to_numeric(group["calculated_vertical_rate_fpm"], errors="coerce")
        altitude_change = pd.to_numeric(group["altitude_change_ft"], errors="coerce")
        valid_interval = stored.gt(0) & stored.le(60)
        if (rate.notna() & ~valid_interval).any():
            raise ValueError(
                f"Aircraft {icao24} has a vertical rate outside the 60-second rule. "
                "current.json was not updated."
            )
        expected = altitude_change / computed * 60
        should_have_rate = valid_interval & altitude_change.notna() & computed.notna()
        rate_gap = (rate - expected).abs()
        if (should_have_rate & (rate.isna() | rate_gap.gt(1e-2))).any():
            raise ValueError(
                f"Aircraft {icao24} is missing a vertical rate the 60-second rule requires. "
                "current.json was not updated."
            )
    return int(identities.nunique())


def pending_names(entries: list[tuple[str, str]], manifest: Manifest) -> list[tuple[str, str]]:
    """Return ``(name, etag)`` pairs that are new or whose etag changed.

    ``entries`` must already be sorted by name. Changed blobs stay in that
    order so a late snapshot is not left behind a newer file.
    """

    pending = []
    for name, etag in entries:
        current = manifest.etag_for(name)
        if current is None or current != etag:
            pending.append((name, etag))
    return pending


def _recompute_affected(frame: pd.DataFrame, affected: set[str]) -> pd.DataFrame:
    labels = frame["icao24"].astype("string")
    mask = labels.isin(affected)
    untouched = frame.loc[~mask]
    touched = frame.loc[mask].drop(columns=list(TRAJECTORY_COLUMNS), errors="ignore")
    recalculated = calculate_trajectory_changes(touched)
    combined = _align_concat([untouched, recalculated])
    if "position_at" in combined.columns:
        combined = combined.sort_values(["icao24", "position_at"], kind="mergesort")
    return combined.reset_index(drop=True)


def _align_concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    present = [frame for frame in frames if frame is not None and not frame.empty]
    if not present:
        columns: list[str] = []
        for frame in frames:
            if frame is not None:
                columns.extend(column for column in frame.columns if column not in columns)
        return pd.DataFrame(columns=columns)
    columns: list[str] = []
    for frame in present:
        for column in frame.columns:
            if column not in columns:
                columns.append(column)
    aligned = [frame.reindex(columns=columns) for frame in present]
    return pd.concat(aligned, ignore_index=True)
