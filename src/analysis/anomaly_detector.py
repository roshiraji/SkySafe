"""Experimental rule screens for saved aircraft observations.

Thresholds are screening values for this dataset. They are not aviation safety
standards, and a flag is not an emergency.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ingestion.opensky_client import DEFAULT_BOUNDING_BOX

UNUSUAL_MEASUREMENT = "unusual_measurement"
DATA_QUALITY = "data_quality"

FLAG_COLUMNS = (
    "observation_id",
    "icao24",
    "callsign",
    "observed_at",
    "rule_id",
    "category",
    "observed_value",
    "threshold",
    "units",
    "explanation",
    "latitude",
    "longitude",
)


@dataclass(frozen=True)
class RuleConfig:
    """Screening thresholds in the processed-table units.

    Altitude thresholds are feet, ground speed is knots, vertical rate is
    feet per minute, and position age is seconds. Comparisons are strict:
    a value equal to a threshold is not flagged.
    """

    vertical_rate_high_fpm: float = 6000.0
    vertical_rate_low_fpm: float = -6000.0
    ground_speed_knots: float = 700.0
    airborne_altitude_ft: float = 50000.0
    on_ground_altitude_ft: float = 5000.0
    on_ground_speed_knots: float = 100.0
    position_age_seconds: float = 300.0
    lamin: float = DEFAULT_BOUNDING_BOX["lamin"]
    lomin: float = DEFAULT_BOUNDING_BOX["lomin"]
    lamax: float = DEFAULT_BOUNDING_BOX["lamax"]
    lomax: float = DEFAULT_BOUNDING_BOX["lomax"]


@dataclass(frozen=True)
class DetectionResult:
    """Flags, separately tracked missing measurements, and stable row ids."""

    observations: pd.DataFrame
    flags: pd.DataFrame
    missing: pd.DataFrame


def detect_anomalies(
    frame: pd.DataFrame,
    config: RuleConfig | None = None,
) -> DetectionResult:
    """Apply every configured rule. One observation may produce several flags."""

    settings = config or RuleConfig()
    if frame.empty:
        empty = frame.copy()
        empty["observation_id"] = pd.Series(dtype="object")
        return DetectionResult(empty, _empty_flags(), _empty_missing())
    observations = _with_ids(_coerce(frame))

    flags = [_flag_frame(observations, mask, **spec) for mask, spec in _rule_specs(observations, settings)]
    present = [item for item in flags if not item.empty]
    combined = pd.concat(present, ignore_index=True) if present else _empty_flags()
    missing = _missing_measurements(observations)
    visible = observations.drop(columns=["_invalid_observed_time", "_invalid_position_time"], errors="ignore")
    return DetectionResult(visible, combined, missing)


def _coerce(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["_invalid_observed_time"] = _raw_time_invalid(prepared, "time")
    prepared["_invalid_position_time"] = _raw_time_invalid(prepared, "time_position")
    for column in ("icao24", "callsign"):
        if column in prepared.columns:
            prepared[column] = prepared[column].map(_clean_text)
    for column in (
        "latitude",
        "longitude",
        "altitude_ft",
        "speed_knots",
        "vertical_rate_fpm",
        "position_age_seconds",
        "time",
        "time_position",
    ):
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    for column in ("observed_at", "position_at"):
        if column in prepared.columns:
            prepared[column] = pd.to_datetime(prepared[column], utc=True, errors="coerce")
    if "on_ground" in prepared.columns:
        prepared["on_ground"] = _as_bool(prepared["on_ground"])
    return prepared


def _with_ids(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["observation_id"] = build_observation_ids(prepared)
    return prepared


def build_observation_ids(frame: pd.DataFrame) -> pd.Series:
    """Return ids that stay the same for the same row contents and order.

    An id is the ICAO24, snapshot time, position time, and coordinates.
    Exact duplicate contents receive ``#2``, ``#3``, and so on, in input order.
    """

    count = len(frame)
    icao = _text_column(frame, "icao24", count)
    if "observed_at" in frame.columns:
        stamps = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
        stamp_text = stamps.dt.strftime("%Y%m%dT%H%M%S%fZ")
        stamp_text = stamp_text.fillna("missing-time")
    else:
        stamp_text = pd.Series(["missing-time"] * count, index=frame.index)
    position_time = _stable_number_text(frame, "time_position", count)
    latitude = _coord_text(frame, "latitude")
    longitude = _coord_text(frame, "longitude")
    key = (
        icao.astype("string")
        + "|"
        + stamp_text.astype("string")
        + "|"
        + position_time.astype("string")
        + "|"
        + latitude.astype("string")
        + "|"
        + longitude.astype("string")
    )
    occurrence = key.groupby(key, sort=False).cumcount() + 1
    return key + "|#" + occurrence.astype(str)


def _rule_specs(frame: pd.DataFrame, config: RuleConfig) -> list[tuple[pd.Series, dict[str, object]]]:
    altitude = _numeric(frame, "altitude_ft")
    speed = _numeric(frame, "speed_knots")
    vertical = _numeric(frame, "vertical_rate_fpm")
    age = _numeric(frame, "position_age_seconds")
    airborne = _is_airborne(frame)
    on_ground = _is_on_ground(frame)
    coordinates = _coordinate_state(frame, config)
    timestamps = _timestamp_state(frame)
    specs: list[tuple[pd.Series, dict[str, object]]] = [
        (
            vertical.gt(config.vertical_rate_high_fpm),
            _spec(
                "vertical_rate_above_6000_fpm",
                UNUSUAL_MEASUREMENT,
                vertical,
                config.vertical_rate_high_fpm,
                "feet per minute",
                "Reported vertical rate is above the experimental +6000 ft/min screen.",
            ),
        ),
        (
            vertical.lt(config.vertical_rate_low_fpm),
            _spec(
                "vertical_rate_below_minus_6000_fpm",
                UNUSUAL_MEASUREMENT,
                vertical,
                config.vertical_rate_low_fpm,
                "feet per minute",
                "Reported vertical rate is below the experimental -6000 ft/min screen.",
            ),
        ),
        (
            speed.gt(config.ground_speed_knots),
            _spec(
                "ground_speed_above_700_knots",
                UNUSUAL_MEASUREMENT,
                speed,
                config.ground_speed_knots,
                "knots",
                "Ground speed is above the experimental 700 knot screen.",
            ),
        ),
        (
            airborne & altitude.gt(config.airborne_altitude_ft),
            _spec(
                "airborne_altitude_above_50000_ft",
                UNUSUAL_MEASUREMENT,
                altitude,
                config.airborne_altitude_ft,
                "feet",
                "Airborne barometric altitude is above the experimental 50000 foot screen.",
            ),
        ),
        (
            on_ground & altitude.gt(config.on_ground_altitude_ft),
            _spec(
                "on_ground_altitude_above_5000_ft",
                DATA_QUALITY,
                altitude,
                config.on_ground_altitude_ft,
                "feet",
                "The row is marked on the ground and the altitude is above 5000 feet.",
            ),
        ),
        (
            on_ground & speed.gt(config.on_ground_speed_knots),
            _spec(
                "on_ground_speed_above_100_knots",
                DATA_QUALITY,
                speed,
                config.on_ground_speed_knots,
                "knots",
                "The row is marked on the ground and the ground speed is above 100 knots.",
            ),
        ),
        (
            age.gt(config.position_age_seconds),
            _spec(
                "position_age_above_300_seconds",
                DATA_QUALITY,
                age,
                config.position_age_seconds,
                "seconds",
                "The saved position is more than 300 seconds older than the snapshot.",
            ),
        ),
        (
            coordinates["invalid"],
            _spec(
                "invalid_coordinates",
                DATA_QUALITY,
                coordinates["value"],
                np.nan,
                "degrees",
                "Latitude or longitude is outside the valid Earth range, not finite, or exactly 0, 0.",
            ),
        ),
        (
            coordinates["outside"],
            _spec(
                "outside_bounding_box",
                DATA_QUALITY,
                coordinates["value"],
                np.nan,
                "degrees",
                "The coordinate is valid and falls outside the configured Palm Beach bounding box.",
            ),
        ),
        (
            speed.lt(0),
            _spec(
                "negative_ground_speed",
                DATA_QUALITY,
                speed,
                0.0,
                "knots",
                "Ground speed is negative. OpenSky ground speed is expected to be zero or positive.",
            ),
        ),
        (
            timestamps["inconsistent"],
            _spec(
                "inconsistent_timestamp",
                DATA_QUALITY,
                age,
                0.0,
                "seconds",
                "The position time is later than the snapshot time, so the position age is negative.",
            ),
        ),
        (
            timestamps["invalid"],
            _spec(
                "invalid_timestamp",
                DATA_QUALITY,
                pd.Series(np.nan, index=frame.index),
                np.nan,
                "timestamp",
                "A numeric snapshot or position time could not be read as a UTC timestamp.",
            ),
        ),
        (
            _duplicate_mask(frame),
            _spec(
                "duplicate_icao24_timestamp",
                DATA_QUALITY,
                pd.Series(np.nan, index=frame.index),
                np.nan,
                "observation",
                "More than one saved row has this ICAO24 and snapshot timestamp.",
            ),
        ),
    ]
    return specs


def _spec(
    rule_id: str,
    category: str,
    values: pd.Series,
    threshold: float,
    units: str,
    explanation: str,
) -> dict[str, object]:
    return {
        "rule_id": rule_id,
        "category": category,
        "values": values,
        "threshold": threshold,
        "units": units,
        "explanation": explanation,
    }


def _flag_frame(frame: pd.DataFrame, mask: pd.Series, **spec: object) -> pd.DataFrame:
    selected = frame.loc[mask.fillna(False)].copy()
    if selected.empty:
        return _empty_flags()
    values = spec["values"]
    assert isinstance(values, pd.Series)
    selected["rule_id"] = spec["rule_id"]
    selected["category"] = spec["category"]
    selected["observed_value"] = values.loc[selected.index]
    selected["threshold"] = spec["threshold"]
    selected["units"] = spec["units"]
    selected["explanation"] = spec["explanation"]
    for column in ("icao24", "callsign", "observed_at", "latitude", "longitude"):
        if column not in selected.columns:
            selected[column] = pd.NA
    return selected.loc[:, list(FLAG_COLUMNS)].reset_index(drop=True)


def _missing_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    context = _ground_context(frame)
    tracked = (
        ("altitude_ft", "feet"),
        ("speed_knots", "knots"),
        ("vertical_rate_fpm", "feet per minute"),
        ("observed_at", "UTC timestamp"),
        ("position_at", "UTC timestamp"),
    )
    for column, units in tracked:
        if column not in frame.columns:
            missing = pd.Series(True, index=frame.index)
        else:
            missing = frame[column].isna()
        rows.append(_missing_rows(frame, missing, column, units, context))
    coordinates = _coordinate_state(frame, RuleConfig())
    rows.append(_missing_rows(frame, coordinates["missing"], "coordinates", "degrees", context))
    present = [item for item in rows if not item.empty]
    if not present:
        return _empty_missing()
    return pd.concat(present, ignore_index=True)


def _missing_rows(
    frame: pd.DataFrame,
    mask: pd.Series,
    measurement: str,
    units: str,
    context: pd.Series,
) -> pd.DataFrame:
    selected = frame.loc[mask.fillna(False)].copy()
    if selected.empty:
        return _empty_missing()
    selected["measurement"] = measurement
    selected["units"] = units
    selected["context"] = context.loc[selected.index].to_numpy()
    columns = ["observation_id", "icao24", "callsign", "observed_at", "measurement", "units", "context"]
    for column in columns:
        if column not in selected.columns:
            selected[column] = pd.NA
    return selected.loc[:, columns].reset_index(drop=True)


def _coordinate_state(frame: pd.DataFrame, config: RuleConfig) -> dict[str, pd.Series]:
    latitude = _numeric(frame, "latitude")
    longitude = _numeric(frame, "longitude")
    lat_values = latitude.to_numpy(dtype=float)
    lon_values = longitude.to_numpy(dtype=float)
    lat_bad = pd.Series(~np.isfinite(lat_values) & latitude.notna().to_numpy(), index=frame.index)
    lon_bad = pd.Series(~np.isfinite(lon_values) & longitude.notna().to_numpy(), index=frame.index)
    lat_range = latitude.notna() & latitude.abs().gt(90)
    lon_range = longitude.notna() & longitude.abs().gt(180)
    zero = latitude.eq(0) & longitude.eq(0)
    invalid = lat_bad | lon_bad | lat_range | lon_range | zero
    missing = (latitude.isna() | longitude.isna()) & ~invalid
    outside = (
        latitude.notna()
        & longitude.notna()
        & ~invalid
        & (
            latitude.lt(config.lamin)
            | latitude.gt(config.lamax)
            | longitude.lt(config.lomin)
            | longitude.gt(config.lomax)
        )
    )
    value = latitude.astype("string") + ", " + longitude.astype("string")
    return {"invalid": invalid, "missing": missing, "outside": outside, "value": value}


def _timestamp_state(frame: pd.DataFrame) -> dict[str, pd.Series]:
    index = frame.index
    observed = frame["observed_at"] if "observed_at" in frame.columns else pd.Series(pd.NaT, index=index)
    position = frame["position_at"] if "position_at" in frame.columns else pd.Series(pd.NaT, index=index)
    age = _numeric(frame, "position_age_seconds")
    inconsistent = (observed.notna() & position.notna() & position.gt(observed)) | age.lt(0)
    invalid_observed = _failed_unix_time(frame, "time", observed) | _stored_invalid(frame, "_invalid_observed_time")
    invalid_position = _failed_unix_time(frame, "time_position", position) | _stored_invalid(
        frame, "_invalid_position_time"
    )
    return {"inconsistent": inconsistent.fillna(False), "invalid": invalid_observed | invalid_position}


def _stored_invalid(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame[column].fillna(False).astype(bool)


def _raw_time_invalid(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index)
    raw = frame[column]
    numeric = pd.to_numeric(raw, errors="coerce")
    text = raw.astype("string").str.strip()
    non_empty = raw.notna() & text.ne("") & ~text.str.lower().isin({"nan", "none", "<na>", "nat"})
    infinite = numeric.notna() & ~np.isfinite(numeric.to_numpy(dtype=float))
    return (non_empty & numeric.isna()) | infinite


def _failed_unix_time(frame: pd.DataFrame, unix_column: str, stamps: pd.Series) -> pd.Series:
    if unix_column not in frame.columns:
        return pd.Series(False, index=frame.index)
    raw = frame[unix_column]
    numeric = pd.to_numeric(raw, errors="coerce")
    non_empty = raw.notna() & raw.astype("string").str.strip().ne("") & raw.astype("string").str.lower().ne("nan")
    failed_number = non_empty & numeric.isna()
    infinite = numeric.notna() & ~np.isfinite(numeric.to_numpy(dtype=float))
    failed_clock = numeric.notna() & np.isfinite(numeric.to_numpy(dtype=float)) & stamps.isna()
    return (failed_number | infinite | failed_clock).fillna(False)


def _duplicate_mask(frame: pd.DataFrame) -> pd.Series:
    if "icao24" not in frame.columns or "observed_at" not in frame.columns:
        return pd.Series(False, index=frame.index)
    key = pd.DataFrame({"icao24": frame["icao24"], "observed_at": frame["observed_at"]})
    usable = key["icao24"].notna() & key["observed_at"].notna()
    duplicated = key.duplicated(keep=False) & usable
    return duplicated.fillna(False)


def _is_airborne(frame: pd.DataFrame) -> pd.Series:
    if "on_ground" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame["on_ground"].eq(False)


def _is_on_ground(frame: pd.DataFrame) -> pd.Series:
    if "on_ground" not in frame.columns:
        return pd.Series(False, index=frame.index)
    return frame["on_ground"].eq(True)


def _ground_context(frame: pd.DataFrame) -> pd.Series:
    context = pd.Series("unknown", index=frame.index)
    if "on_ground" not in frame.columns:
        return context
    context.loc[frame["on_ground"].eq(False)] = "airborne"
    context.loc[frame["on_ground"].eq(True)] = "on_ground"
    return context


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _stable_number_text(frame: pd.DataFrame, column: str, count: int) -> pd.Series:
    """Format a numeric id part so an integer and the same float stay identical."""

    if column not in frame.columns:
        return pd.Series(["missing"] * count, index=frame.index, dtype="object")
    return pd.Series(
        [_stable_number(value) for value in frame[column].tolist()],
        index=frame.index,
        dtype="object",
    )


def _stable_number(value: object) -> str:
    if _clean_text(value) is None:
        return "missing"
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        text = _clean_text(value)
        return "missing" if text is None else text
    number = float(number)
    if np.isfinite(number) and abs(number) < 1e15 and number.is_integer():
        return str(int(number))
    if np.isfinite(number):
        return format(number, ".10g")
    return "missing"


def _text_column(frame: pd.DataFrame, column: str, count: int) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(["missing"] * count, index=frame.index)
    return frame[column].map(lambda value: "missing" if _clean_text(value) is None else str(_clean_text(value)))


def _coord_text(frame: pd.DataFrame, column: str) -> pd.Series:
    values = _numeric(frame, column)
    return values.map(lambda value: "na" if pd.isna(value) else f"{float(value):.5f}")


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    text = series.astype("string").str.strip().str.lower()
    mapped = text.map({"true": True, "false": False, "1": True, "0": False})
    numeric = pd.to_numeric(series, errors="coerce")
    from_number = pd.Series(pd.NA, index=series.index, dtype="boolean")
    from_number.loc[numeric.eq(1)] = True
    from_number.loc[numeric.eq(0)] = False
    return mapped.astype("boolean").fillna(from_number)


def _clean_text(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return None
    return text


def _empty_flags() -> pd.DataFrame:
    return pd.DataFrame(columns=list(FLAG_COLUMNS))


def _empty_missing() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["observation_id", "icao24", "callsign", "observed_at", "measurement", "units", "context"]
    )
