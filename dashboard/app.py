"""SkySafe dashboard.

Reads the processed aircraft Parquet file and shows saved observations.
Anomaly detection is not implemented. This view does not label aircraft
or predict outcomes.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ingestion.opensky_client import (  # noqa: E402
    OpenSkyConfig,
    OpenSkyConfigError,
    latest_raw_path,
    state_vectors_to_records,
)

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "aircraft.parquet"
TRACK_GAP_MINUTES = 30
TRACK_GAP_SECONDS = TRACK_GAP_MINUTES * 60

CHANGE_COLUMNS = (
    "altitude_change_ft",
    "speed_change_knots",
    "calculated_vertical_rate_fpm",
)
ALTITUDE_FIELDS = (
    ("altitude_ft", "Altitude (ft)"),
    ("baro_altitude", "Barometric altitude (m)"),
)
SPEED_FIELDS = (
    ("speed_knots", "Ground speed (knots)"),
    ("velocity", "Ground speed (m/s)"),
)
LATEST_TABLE_COLUMNS = (
    "icao24",
    "callsign",
    "origin_country",
    "latitude",
    "longitude",
    "altitude_ft",
    "baro_altitude",
    "speed_knots",
    "velocity",
    "observed_at",
    "position_at",
    "position_age_seconds",
)
RAW_DISPLAY_COLUMNS = [
    "icao24",
    "callsign",
    "origin_country",
    "latitude",
    "longitude",
    "baro_altitude",
    "velocity",
    "vertical_rate",
    "on_ground",
    "true_track",
    "squawk",
]
COLUMN_LABELS = {
    "observed_at": "Observed at (UTC)",
    "position_at": "Position at (UTC)",
    "time": "Observation time (UTC)",
    "time_delta_seconds": "Gap (seconds)",
    "altitude_change_ft": "Altitude change (ft)",
    "speed_change_knots": "Speed change (knots)",
    "calculated_vertical_rate_fpm": "Calculated vertical rate (ft/min)",
    "altitude_ft": "Altitude (ft)",
    "baro_altitude": "Barometric altitude (m)",
    "speed_knots": "Ground speed (knots)",
    "velocity": "Ground speed (m/s)",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "position_age_seconds": "Position age at save (seconds)",
    "icao24": "ICAO24",
    "callsign": "Callsign",
    "origin_country": "Origin country",
}


@dataclass
class LoadResult:
    """Processed table, plus a message when the file cannot be used."""

    frame: pd.DataFrame
    problem: str | None = None
    notice: str | None = None


def load_processed_aircraft(path: Path = PROCESSED_PATH) -> LoadResult:
    """Read the processed Parquet file. Missing and empty files do not raise."""

    path = Path(path)
    if path.is_dir():
        return LoadResult(
            pd.DataFrame(),
            problem=f"{path.name} is a directory, not a Parquet file.",
        )
    if not path.is_file():
        return LoadResult(pd.DataFrame(), notice=_missing_file_notice(path))
    if path.stat().st_size == 0:
        return LoadResult(
            pd.DataFrame(),
            problem=f"{path.name} is empty and is not a valid Parquet file.",
        )
    try:
        frame = pd.read_parquet(path, engine="pyarrow")
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        if len(detail) > 240:
            detail = detail[:237] + "..."
        return LoadResult(
            pd.DataFrame(),
            problem=f"Could not read {path.name}. {detail}",
        )
    if not isinstance(frame, pd.DataFrame):
        return LoadResult(
            pd.DataFrame(),
            problem=f"{path.name} did not contain a table.",
        )
    prepared = prepare_frame(frame)
    if prepared.empty:
        return LoadResult(
            prepared,
            notice=f"{path.name} contains no observations.",
        )
    return LoadResult(prepared)


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy the table and coerce the fields the dashboard displays."""

    prepared = frame.copy()
    for column in ("icao24", "callsign"):
        if column in prepared.columns:
            prepared[column] = prepared[column].map(_clean_text)
    for column in (
        "latitude",
        "longitude",
        "altitude_ft",
        "baro_altitude",
        "speed_knots",
        "velocity",
        "altitude_change_ft",
        "speed_change_knots",
        "calculated_vertical_rate_fpm",
        "vertical_rate_fpm",
        "position_age_seconds",
        "time_delta_seconds",
    ):
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    for column in ("observed_at", "position_at"):
        if column in prepared.columns:
            prepared[column] = _timestamps(prepared[column])
    return prepared


def observation_summary(frame: pd.DataFrame) -> dict[str, object]:
    """Count aircraft and observations, and find the newest timestamp."""

    has_icao24 = "icao24" in frame.columns
    unique = int(frame["icao24"].dropna().nunique()) if has_icao24 else 0
    return {
        "unique_aircraft": unique,
        "observations": int(len(frame)),
        "latest": latest_timestamp(frame),
        "has_icao24": has_icao24,
    }


def latest_timestamp(frame: pd.DataFrame) -> pd.Timestamp | None:
    """Return the newest observation time in UTC, when one exists."""

    column = time_column(frame)
    if column is None:
        return None
    stamps = _timestamps(frame[column])
    if not stamps.notna().any():
        return None
    return pd.Timestamp(stamps.max())


def latest_known_positions(frame: pd.DataFrame) -> pd.DataFrame:
    """Return one map point per aircraft: its newest usable position.

    Rows with missing or out-of-range coordinates are omitted. Earlier
    positions for the same aircraft are not returned, so a duplicate
    location is not plotted again.
    """

    if frame.empty or not {"icao24", "latitude", "longitude"}.issubset(frame.columns):
        return frame.iloc[0:0].copy()

    working = frame.copy()
    working["icao24"] = working["icao24"].map(_clean_text)
    working["latitude"] = pd.to_numeric(working["latitude"], errors="coerce")
    working["longitude"] = pd.to_numeric(working["longitude"], errors="coerce")
    working = working.dropna(subset=["icao24", "latitude", "longitude"])
    usable = working["latitude"].between(-90, 90) & working["longitude"].between(-180, 180)
    working = working.loc[usable]
    if working.empty:
        return working.reset_index(drop=True)

    column = time_column(working)
    if column is not None:
        working = working.assign(_skysafe_sort_time=_timestamps(working[column]))
        working = working.sort_values("_skysafe_sort_time", kind="mergesort")
        working = working.drop(columns="_skysafe_sort_time")
    working = working.drop_duplicates(subset=["icao24"], keep="last")
    return working.reset_index(drop=True)


def missing_coordinate_count(frame: pd.DataFrame) -> int | None:
    """Count rows that cannot be mapped. None means the columns are absent."""

    if "latitude" not in frame.columns or "longitude" not in frame.columns:
        return None
    latitude = pd.to_numeric(frame["latitude"], errors="coerce")
    longitude = pd.to_numeric(frame["longitude"], errors="coerce")
    usable = latitude.between(-90, 90) & longitude.between(-180, 180)
    return int((~usable).sum())


def aircraft_choices(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """Build dropdown labels of ``callsign (icao24)`` for each aircraft."""

    if frame.empty or "icao24" not in frame.columns:
        return []
    working = frame.dropna(subset=["icao24"]).copy()
    if working.empty:
        return []
    column = time_column(working)
    if column is not None:
        working = working.assign(_skysafe_sort_time=_timestamps(working[column]))
        working = working.sort_values("_skysafe_sort_time", kind="mergesort")
    choices: list[tuple[str, str]] = []
    for icao24, group in working.groupby("icao24", sort=False):
        identity = _clean_text(icao24)
        if not identity:
            continue
        callsign = _latest_callsign(group)
        label = f"{callsign} ({identity})" if callsign else f"no callsign ({identity})"
        choices.append((label, identity))
    choices.sort(key=lambda item: item[0].casefold())
    return choices


def aircraft_history(frame: pd.DataFrame, icao24: str) -> pd.DataFrame:
    """Return one aircraft's observations, oldest first, without duplicate times."""

    if frame.empty or "icao24" not in frame.columns:
        return frame.iloc[0:0].copy()
    history = frame.loc[frame["icao24"].map(_clean_text) == str(icao24)].copy()
    column = time_column(history)
    if column is not None:
        history = history.assign(_skysafe_sort_time=_timestamps(history[column]))
        history = history.sort_values("_skysafe_sort_time", kind="mergesort")
        history = history.drop_duplicates(subset=["_skysafe_sort_time"], keep="last")
        history = history.drop(columns="_skysafe_sort_time")
    return history.reset_index(drop=True)


def time_series_frame(
    history: pd.DataFrame,
    value_column: str,
    gap_seconds: int = TRACK_GAP_SECONDS,
) -> pd.DataFrame:
    """Return time, value, and segment columns for one Streamlit line chart.

    Missing values and duplicate timestamps are removed. A new segment starts
    after a gap longer than ``gap_seconds``, so those points are not treated
    as one continuous flight.
    """

    empty = pd.DataFrame(columns=["time", "value", "segment"])
    column = time_column(history)
    if history.empty or column is None or value_column not in history.columns:
        return empty
    working = pd.DataFrame(
        {
            "time": _timestamps(history[column]),
            "value": pd.to_numeric(history[value_column], errors="coerce"),
        }
    )
    working = working.dropna(subset=["time", "value"])
    working = working.sort_values("time", kind="mergesort")
    working = working.drop_duplicates(subset=["time"], keep="last")
    if working.empty:
        return empty
    gaps = working["time"].diff().dt.total_seconds()
    new_segment = gaps.gt(gap_seconds) | gaps.lt(0)
    working["segment"] = new_segment.fillna(False).cumsum().astype(int) + 1
    working["segment"] = "Segment " + working["segment"].astype(str)
    return working.reset_index(drop=True)


def present_change_columns(frame: pd.DataFrame) -> list[str]:
    """Return change columns that this file actually contains."""

    return [column for column in CHANGE_COLUMNS if column in frame.columns]


def time_column(frame: pd.DataFrame) -> str | None:
    """Prefer the processed observation time, then position time, then Unix time."""

    fallback = None
    for name in ("observed_at", "position_at", "time"):
        if name not in frame.columns:
            continue
        if fallback is None:
            fallback = name
        if frame[name].notna().any():
            return name
    return fallback


def first_present(
    frame: pd.DataFrame,
    fields: tuple[tuple[str, str], ...],
) -> tuple[str, str] | None:
    """Return the first ``(column, label)`` pair whose column exists."""

    for column, label in fields:
        if column in frame.columns:
            return column, label
    return None


def status_message(latest: pd.Timestamp | None, now: datetime) -> str:
    """Describe the saved data as latest known positions, and give its age."""

    return (
        "These are the latest known positions from the saved file, not a real-time track. "
        f"Newest observation: {format_timestamp(latest)}. Data age: {format_age(latest, now)}."
    )


def format_timestamp(value: object) -> str:
    """Format a timestamp as UTC, or ``unavailable`` when it is missing."""

    if value is None or pd.isna(value):
        return "unavailable"
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.strftime("%Y-%m-%d %H:%M:%S UTC")


def format_age(latest: object, now: datetime) -> str:
    """Describe how long ago ``latest`` was, relative to ``now``."""

    if latest is None or pd.isna(latest):
        return "unknown"
    stamp = pd.Timestamp(latest)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    current = pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    seconds = int((current - stamp).total_seconds())
    if seconds < 0:
        return "ahead of this computer's clock"
    if seconds < 60:
        unit = "second" if seconds == 1 else "seconds"
        return f"{seconds} {unit}"
    minutes, remainder = divmod(seconds, 60)
    if minutes < 60:
        if remainder == 0:
            unit = "minute" if minutes == 1 else "minutes"
            return f"{minutes} {unit}"
        return f"{minutes} minutes {remainder} seconds"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        hour_unit = "hour" if hours == 1 else "hours"
        if minutes == 0:
            return f"{hours} {hour_unit}"
        minute_unit = "minute" if minutes == 1 else "minutes"
        return f"{hours} {hour_unit} {minutes} {minute_unit}"
    days, hours = divmod(hours, 24)
    day_unit = "day" if days == 1 else "days"
    if hours == 0:
        return f"{days} {day_unit}"
    hour_unit = "hour" if hours == 1 else "hours"
    return f"{days} {day_unit} {hours} {hour_unit}"


def main() -> None:
    st.set_page_config(page_title="SkySafe", layout="wide")
    st.title("SkySafe")
    st.caption(
        "Saved OpenSky observations for Palm Beach County. "
        "This page reads data/processed/aircraft.parquet and shows latest known positions. "
        "It is not a live track. Anomaly detection is not implemented."
    )

    config, config_error = _load_config()
    if config_error:
        st.warning(f"Configuration error: {config_error}")
    elif config is not None:
        _show_bounding_box(config)

    _show_processed_dashboard()

    with st.expander("Latest raw OpenSky snapshot"):
        _show_raw_snapshot(config, config_error)


def _show_processed_dashboard() -> None:
    st.subheader("Processed observations")
    result = load_processed_aircraft(PROCESSED_PATH)
    if result.problem:
        st.error(result.problem)
        st.info("The summary, map, and aircraft history need a readable Parquet file.")
        return

    now = datetime.now(timezone.utc)
    summary = observation_summary(result.frame)
    unique, observations, latest = st.columns(3)
    unique.metric("Unique aircraft (ICAO24)", f"{summary['unique_aircraft']}")
    observations.metric("Observations", f"{summary['observations']}")
    latest.metric("Latest observation", format_timestamp(summary["latest"]))
    st.info(status_message(summary["latest"], now))
    st.caption(
        "Reload the page after a new Parquet file is written. "
        "This page does not refresh itself and does not follow aircraft live."
    )

    if not summary["has_icao24"] and not result.frame.empty:
        st.warning("This file has no ICAO24 column, so aircraft cannot be counted or selected.")
    if result.notice:
        st.info(result.notice)
    if result.frame.empty:
        return

    _show_map(result.frame)
    _show_aircraft_history(result.frame, now)


def _show_map(frame: pd.DataFrame) -> None:
    st.subheader("Latest known positions")
    st.caption(
        "Each marker is the newest saved position for that aircraft. "
        "The map is not real-time tracking, and positions are not connected into a flight path."
    )
    if "latitude" not in frame.columns or "longitude" not in frame.columns:
        st.warning("This file has no latitude and longitude columns, so there is no map.")
        return

    positions = latest_known_positions(frame)
    omitted = missing_coordinate_count(frame)
    if positions.empty:
        st.warning("No observations have usable latitude and longitude.")
    else:
        st.map(
            positions.loc[:, ["latitude", "longitude"]],
            latitude="latitude",
            longitude="longitude",
        )
        table_columns = [column for column in LATEST_TABLE_COLUMNS if column in positions.columns]
        st.dataframe(
            _display_table(positions, table_columns),
            width="stretch",
            hide_index=True,
        )
    if omitted:
        st.caption(
            f"{omitted} observations were left off the map because latitude or longitude "
            "was missing or invalid."
        )


def _show_aircraft_history(frame: pd.DataFrame, now: datetime) -> None:
    st.subheader("Aircraft history")
    choices = aircraft_choices(frame)
    if not choices:
        st.info("No ICAO24 identifiers are available to select.")
        return

    labels = [label for label, _icao24 in choices]
    selected_label = st.selectbox(
        "Aircraft",
        options=labels,
        help="Each option is the callsign and the ICAO24 address.",
    )
    icao24 = dict(choices)[selected_label]
    st.caption(
        "The selection shows saved history for that aircraft. "
        "It does not start real-time tracking."
    )

    history = aircraft_history(frame, icao24)
    if history.empty:
        st.info("No saved observations were found for this aircraft.")
        return

    newest = history.iloc[-1]
    observed = latest_timestamp(history)
    st.write(
        f"{len(history)} saved observations for {selected_label}. "
        f"Latest observation: {format_timestamp(observed)} "
        f"({format_age(observed, now)} before this page loaded)."
    )
    _write_latest_values(newest)
    age_note = _position_age_text(newest)
    if age_note:
        st.caption(age_note)

    st.caption(
        f"Altitude and ground speed use the saved observation time. "
        f"A gap longer than {TRACK_GAP_MINUTES} minutes starts a new segment "
        "and is not drawn as one continuous flight."
    )
    altitude = first_present(history, ALTITUDE_FIELDS)
    speed = first_present(history, SPEED_FIELDS)
    left, right = st.columns(2)
    with left:
        if altitude is None:
            st.info("No altitude column is available for this file.")
        else:
            _render_time_series(history, altitude[0], altitude[1])
    with right:
        if speed is None:
            st.info("No ground-speed column is available for this file.")
        else:
            _render_time_series(history, speed[0], speed[1])

    _show_changes(history)


def _render_time_series(history: pd.DataFrame, column: str, label: str) -> None:
    st.markdown(f"**{label}**")
    series = time_series_frame(history, column)
    if series.empty:
        st.info(f"No {label.lower()} values are available for this aircraft.")
        return
    if len(series) == 1:
        row = series.iloc[0]
        st.write(f"{row['value']:,.1f} at {format_timestamp(row['time'])}.")
        st.caption("One saved observation is shown as a value, not as a track.")
        return

    for index, (_segment, part) in enumerate(series.groupby("segment", sort=False)):
        if index > 0:
            st.caption(
                "This segment is not connected to the earlier observations. "
                f"The gap is longer than {TRACK_GAP_MINUTES} minutes."
            )
        if len(part) >= 2:
            st.line_chart(
                part[["time", "value"]],
                x="time",
                y="value",
                x_label="Time (UTC)",
                y_label=label,
            )
        else:
            row = part.iloc[0]
            st.write(f"{row['value']:,.1f} at {format_timestamp(row['time'])}.")


def _show_changes(history: pd.DataFrame) -> None:
    columns = present_change_columns(history)
    st.subheader("Changes between observations")
    if not columns:
        st.info(
            "This file does not include altitude change, speed change, "
            "or calculated vertical rate."
        )
        return

    st.caption(
        "Blank cells are missing values. The first observation has no previous point. "
        "Calculated vertical rate is stored only when the gap is greater than 0 seconds "
        "and at most 60 seconds. These columns describe the saved track. "
        "They are not a safety judgment."
    )
    display_columns: list[str] = []
    timestamp = time_column(history)
    if timestamp is not None:
        display_columns.append(timestamp)
    if "time_delta_seconds" in history.columns:
        display_columns.append("time_delta_seconds")
    display_columns.extend(columns)
    st.dataframe(
        _display_table(history, display_columns),
        width="stretch",
        hide_index=True,
    )


def _show_bounding_box(config: OpenSkyConfig) -> None:
    box = config.bounding_box
    st.subheader("Bounding box")
    st.write(
        f"Latitude {box.lamin} to {box.lamax}, "
        f"longitude {box.lomin} to {box.lomax} "
        f"({box.area_sq_degrees:.2f} square degrees)."
    )


def _show_raw_snapshot(config: OpenSkyConfig | None, config_error: str | None) -> None:
    """Keep the previous snapshot view available from the local raw JSON files."""

    if config is None:
        detail = config_error or "OpenSky configuration is unavailable."
        st.info(f"The raw snapshot needs a valid OpenSky configuration. {detail}")
        return

    raw_path = latest_raw_path(config.raw_dir)
    if raw_path is None:
        st.info(
            "No raw responses in "
            f"`{config.raw_dir}` yet. From the project root, run "
            "`python -m ingestion.opensky_client`."
        )
        return

    try:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        st.warning(f"Could not read `{raw_path.name}`: {exc}")
        return
    if not isinstance(payload, dict):
        st.warning(f"`{raw_path.name}` was not a JSON object.")
        return

    records = state_vectors_to_records(payload)
    frame = pd.DataFrame.from_records(records)
    st.write(
        f"File `{raw_path.name}` · OpenSky time `{payload.get('time')}` · {len(frame)} aircraft."
    )
    st.caption("This is the newest raw JSON snapshot saved by the OpenSky client.")
    if frame.empty:
        st.warning("The latest response did not include any state vectors.")
        return

    columns = [column for column in RAW_DISPLAY_COLUMNS if column in frame.columns]
    st.dataframe(frame[columns], width="stretch", hide_index=True)
    positions = frame.dropna(subset=["latitude", "longitude"])
    if not positions.empty:
        st.markdown("**Positions in the raw snapshot**")
        st.map(positions, latitude="latitude", longitude="longitude")


def _load_config() -> tuple[OpenSkyConfig | None, str | None]:
    try:
        config = OpenSkyConfig.from_env(
            env_file=PROJECT_ROOT / ".env",
            project_root=PROJECT_ROOT,
        )
    except (OpenSkyConfigError, ValueError) as exc:
        return None, str(exc)
    return config, None


def _display_table(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    table = frame.loc[:, columns].copy()
    for column in table.columns:
        if pd.api.types.is_datetime64_any_dtype(table[column]):
            stamps = _timestamps(table[column])
            table[column] = stamps.dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        elif pd.api.types.is_numeric_dtype(table[column]) and not pd.api.types.is_bool_dtype(
            table[column]
        ):
            table[column] = pd.to_numeric(table[column], errors="coerce").round(1)
    return table.rename(columns={column: COLUMN_LABELS.get(column, column) for column in table.columns})


def _write_latest_values(row: pd.Series) -> None:
    altitude = first_present(pd.DataFrame([row]), ALTITUDE_FIELDS)
    speed = first_present(pd.DataFrame([row]), SPEED_FIELDS)
    altitude_text = "unavailable"
    speed_text = "unavailable"
    if altitude is not None:
        altitude_text = _format_number(row.get(altitude[0]))
        altitude_text = f"{altitude_text} ({altitude[1]})"
    if speed is not None:
        speed_text = _format_number(row.get(speed[0]))
        speed_text = f"{speed_text} ({speed[1]})"
    st.write(f"Latest saved altitude: {altitude_text}. Latest saved ground speed: {speed_text}.")


def _position_age_text(row: pd.Series) -> str | None:
    if "position_age_seconds" not in row.index or pd.isna(row["position_age_seconds"]):
        return None
    seconds = float(row["position_age_seconds"])
    if seconds < 0:
        return "The saved position time is later than the observation time."
    shown = f"{seconds:.0f}"
    return (
        f"When this observation was saved, the position report was {shown} seconds "
        "older than the observation. That age is inside the snapshot, not a live feed."
    )


def _format_number(value: object) -> str:
    if value is None or pd.isna(value):
        return "unavailable"
    return f"{float(value):,.1f}"


def _latest_callsign(group: pd.DataFrame) -> str | None:
    if "callsign" not in group.columns:
        return None
    for value in reversed(group["callsign"].tolist()):
        text = _clean_text(value)
        if text:
            return text
    return None


def _clean_text(value: object) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    text = str(value).strip()
    return text or None


def _timestamps(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True, errors="coerce")
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return pd.to_datetime(series, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


def _missing_file_notice(path: Path) -> str:
    return (
        f"No processed file was found at `{path.as_posix()}`. "
        "From the project root in PowerShell, set `$env:PYTHONPATH = \"src\"` and run "
        "`python -m processing.aircraft_processor`, then reload this page. "
        "Ingest OpenSky snapshots first if `data/raw` is empty."
    )


if __name__ == "__main__":
    main()
