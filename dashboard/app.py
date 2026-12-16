"""SkySafe dashboard.

Reads the processed aircraft Parquet file and shows saved observations.
Anomaly screens are experimental ranks of saved rows. They do not label an
aircraft as being in an emergency, and this view is not live tracking.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dashboard import azure_data  # noqa: E402
from ingestion.opensky_client import (  # noqa: E402
    DEFAULT_BOUNDING_BOX,
    OpenSkyConfig,
    OpenSkyConfigError,
    latest_raw_path,
    state_vectors_to_records,
)

PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "aircraft.parquet"
LOCAL_SOURCE = "Local Parquet"
AZURE_SOURCE = "Azure Blob Storage"
DATA_CACHE_TTL = "5m"
TRACK_GAP_MINUTES = 30
TRACK_GAP_SECONDS = TRACK_GAP_MINUTES * 60
# The map element is a fixed size so a wide page does not stretch the same
# zoom across extra longitude. The camera is fitted to the monitored box.
MAP_PIXEL_WIDTH = 760
MAP_PIXEL_HEIGHT = 560
MARKER_COLOR = [11, 58, 130, 230]
MARKER_OUTLINE = [255, 255, 255, 255]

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


def snapshot_timestamps(frame: pd.DataFrame) -> pd.Series:
    """Return the collection time for each row, not the aircraft position time.

    ``observed_at`` is the processed snapshot clock. ``time`` is the same
    instant as a Unix second. ``position_at`` is intentionally not used.
    """

    if "observed_at" in frame.columns and pd.to_datetime(frame["observed_at"], utc=True, errors="coerce").notna().any():
        return pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
    if "time" in frame.columns and pd.to_numeric(frame["time"], errors="coerce").notna().any():
        return pd.to_datetime(pd.to_numeric(frame["time"], errors="coerce"), unit="s", utc=True, errors="coerce")
    return pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")


def latest_snapshot_positions(frame: pd.DataFrame) -> pd.DataFrame:
    """Return positions from the newest processed snapshot only."""

    stamps = snapshot_timestamps(frame)
    if not stamps.notna().any():
        return frame.iloc[0:0].copy()
    latest = stamps.max()
    return latest_known_positions(frame.loc[stamps.eq(latest)].copy())


def filter_snapshot_dates(frame: pd.DataFrame, start_date: object, end_date: object) -> pd.DataFrame:
    """Keep rows whose snapshot date falls in the inclusive UTC date range."""

    stamps = snapshot_timestamps(frame)
    if not stamps.notna().any():
        return frame.iloc[0:0].copy()
    start = pd.Timestamp(start_date).tz_localize("UTC") if pd.Timestamp(start_date).tzinfo is None else pd.Timestamp(start_date).tz_convert("UTC")
    end = pd.Timestamp(end_date).tz_localize("UTC") if pd.Timestamp(end_date).tzinfo is None else pd.Timestamp(end_date).tz_convert("UTC")
    start = start.normalize()
    end = end.normalize() + pd.Timedelta(days=1)
    return frame.loc[stamps.ge(start) & stamps.lt(end)].copy()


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


def map_marker_frame(positions: pd.DataFrame) -> pd.DataFrame:
    """Build hover fields for real, validated positions.

    The frame contains only rows that already have a usable latitude and
    longitude. It does not add a point at the map center.
    """

    columns = ["latitude", "longitude", "callsign", "icao24", "altitude", "ground_speed"]
    if positions.empty:
        return pd.DataFrame(columns=columns)

    markers: list[dict[str, object]] = []
    for row in positions.to_dict(orient="records"):
        latitude = pd.to_numeric(row.get("latitude"), errors="coerce")
        longitude = pd.to_numeric(row.get("longitude"), errors="coerce")
        if pd.isna(latitude) or pd.isna(longitude):
            continue
        if not (-90 <= float(latitude) <= 90 and -180 <= float(longitude) <= 180):
            continue
        callsign = _clean_text(row.get("callsign")) or "no callsign"
        icao24 = _clean_text(row.get("icao24")) or "unavailable"
        markers.append(
            {
                "latitude": float(latitude),
                "longitude": float(longitude),
                "callsign": callsign,
                "icao24": icao24,
                "altitude": _measurement_text(
                    row,
                    (("altitude_ft", "ft"), ("baro_altitude", "m")),
                ),
                "ground_speed": _measurement_text(
                    row,
                    (("speed_knots", "knots"), ("velocity", "m/s")),
                ),
            }
        )
    return pd.DataFrame(markers, columns=columns)


def map_view_state(box: object | None = None) -> pdk.ViewState:
    """Center the camera on the monitored box and choose a zoom that contains it.

    Deck.gl positions are ``[longitude, latitude]``. The zoom is calculated for
    ``MAP_PIXEL_WIDTH`` by ``MAP_PIXEL_HEIGHT``, which is also the chart size.
    A stretched full-width chart at the old zoom reached west of the collection
    boundary, where Clewiston is labeled.
    """

    if box is None:
        lamin = float(DEFAULT_BOUNDING_BOX["lamin"])
        lamax = float(DEFAULT_BOUNDING_BOX["lamax"])
        lomin = float(DEFAULT_BOUNDING_BOX["lomin"])
        lomax = float(DEFAULT_BOUNDING_BOX["lomax"])
    else:
        lamin = float(box.lamin)
        lamax = float(box.lamax)
        lomin = float(box.lomin)
        lomax = float(box.lomax)
    return pdk.ViewState(
        latitude=(lamin + lamax) / 2,
        longitude=(lomin + lomax) / 2,
        zoom=fit_bounding_zoom(lamin, lamax, lomin, lomax),
        pitch=0,
        bearing=0,
    )


def fit_bounding_zoom(lamin: float, lamax: float, lomin: float, lomax: float) -> float:
    """Return a Web Mercator zoom that keeps the box inside the fixed map size."""

    padding = 28
    width = max(MAP_PIXEL_WIDTH - 2 * padding, 64)
    height = max(MAP_PIXEL_HEIGHT - 2 * padding, 64)
    lon_span = max(lomax - lomin, 1e-6)
    lat_fraction = abs(_mercator_y(lamax) - _mercator_y(lamin)) / (2 * math.pi)
    lat_fraction = max(lat_fraction, 1e-9)
    # Deck.gl and Mapbox use a 512-pixel world at zoom 0. A 256-pixel formula
    # is one zoom level too close and clips the north, south, and east edges.
    tile_size = 512
    zoom_lon = math.log2(360 * width / (tile_size * lon_span))
    zoom_lat = math.log2(height / (tile_size * lat_fraction))
    return round(min(zoom_lon, zoom_lat) - 0.08, 2)


def bounding_ring(box: object) -> list[list[float]]:
    """Return the box outline as ``[longitude, latitude]`` corners.

    The order is southwest, southeast, northeast, northwest. These are the
    configured collection edges. This function does not change them.
    """

    return [
        [float(box.lomin), float(box.lamin)],
        [float(box.lomax), float(box.lamin)],
        [float(box.lomax), float(box.lamax)],
        [float(box.lomin), float(box.lamax)],
    ]


def bounding_polygon_layer(box: object) -> pdk.Layer:
    """Draw the monitored box. Deck.gl reads each corner as longitude, then latitude."""

    return pdk.Layer(
        "PolygonLayer",
        data=[{"coordinates": bounding_ring(box)}],
        get_polygon="coordinates",
        get_fill_color=[11, 58, 130, 28],
        get_line_color=[11, 58, 130, 200],
        stroked=True,
        filled=True,
        line_width_min_pixels=2,
        pickable=False,
    )


def _mercator_y(latitude: float) -> float:
    radians = math.radians(latitude)
    return math.log(math.tan(math.pi / 4 + radians / 2))


def saved_position_deck(markers: pd.DataFrame, box: object | None = None) -> pdk.Deck:
    """Map of saved positions. The camera frames the monitored box."""

    layers: list[pdk.Layer] = []
    if box is not None:
        layers.append(bounding_polygon_layer(box))
    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=markers,
            get_position="[longitude, latitude]",
            get_fill_color=MARKER_COLOR,
            get_line_color=MARKER_OUTLINE,
            stroked=True,
            filled=True,
            line_width_min_pixels=1,
            get_radius=90,
            radius_min_pixels=4,
            radius_max_pixels=9,
            pickable=True,
        )
    )
    return pdk.Deck(
        layers=layers,
        initial_view_state=map_view_state(box),
        map_provider="carto",
        map_style="light",
        tooltip={
            "html": (
                "<b>{callsign}</b><br/>"
                "ICAO24: {icao24}<br/>"
                "Altitude: {altitude}<br/>"
                "Ground speed: {ground_speed}"
            ),
            "style": {"backgroundColor": "#ffffff", "color": "#10233f"},
        },
    )


def aircraft_choices(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """Build labels of ``callsign (icao24) · N observations``.

    The busiest aircraft is first, so it is the default selection. Ties use
    the label. Callsign and ICAO24 both stay in the text so the dropdown
    search can find either one.
    """

    if frame.empty or "icao24" not in frame.columns:
        return []
    working = frame.dropna(subset=["icao24"]).copy()
    if working.empty:
        return []
    column = time_column(working)
    if column is not None:
        working = working.assign(_skysafe_sort_time=_timestamps(working[column]))
        working = working.sort_values("_skysafe_sort_time", kind="mergesort")
    choices: list[tuple[str, str, int]] = []
    for icao24, group in working.groupby("icao24", sort=False):
        identity = _clean_text(icao24)
        if not identity:
            continue
        callsign = _latest_callsign(group)
        name = f"{callsign} ({identity})" if callsign else f"no callsign ({identity})"
        count = int(len(group))
        label = f"{name} · {count:,} observations"
        choices.append((label, identity, count))
    choices.sort(key=lambda item: (-item[2], item[0].casefold()))
    return [(label, identity) for label, identity, _count in choices]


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


def padded_domain(values: pd.Series, minimum_pad: float) -> tuple[float, float]:
    """Return an axis range that shows the variation instead of starting at zero."""

    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return 0.0, 1.0
    low = float(numeric.min())
    high = float(numeric.max())
    pad = max((high - low) * 0.12, minimum_pad)
    return low - pad, high + pad


def value_pad(label: str) -> float:
    """Choose a small axis pad in the units named by the chart label."""

    lowered = label.casefold()
    if "knot" in lowered or "m/s" in lowered:
        return 5.0
    if "(m)" in lowered:
        return 30.0
    return 100.0


def time_domain(times: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Pad a UTC time axis enough to show the first and last points."""

    stamps = _timestamps(times).dropna()
    start = pd.Timestamp(stamps.min())
    end = pd.Timestamp(stamps.max())
    span = end - start
    pad = max(span * 0.08, pd.Timedelta(seconds=20))
    return start - pad, end + pad


def time_axis_format(start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Pick a UTC tick format that stays readable for the span being shown."""

    span = end - start
    if span <= pd.Timedelta(hours=2):
        return "%H:%M:%S"
    if span <= pd.Timedelta(days=2):
        return "%m-%d %H:%M"
    return "%Y-%m-%d"


def history_chart(series: pd.DataFrame, label: str) -> alt.Chart:
    """Line chart with a point at each saved observation and UTC tooltips.

    ``series`` is one segment from ``time_series_frame``. A single-row series
    is not charted by the page; the caller shows the value instead.
    """

    plot = series.copy()
    plot["time_utc"] = plot["time"].map(format_timestamp)
    y_min, y_max = padded_domain(plot["value"], value_pad(label))
    x_min, x_max = time_domain(plot["time"])
    return (
        alt.Chart(plot)
        .mark_line(
            point={"size": 80, "filled": True, "color": "#0B3A82"},
            color="#0B3A82",
            strokeWidth=2,
        )
        .encode(
            x=alt.X(
                "time:T",
                title="Time (UTC)",
                scale=alt.Scale(
                    type="utc",
                    domain=[x_min.isoformat(), x_max.isoformat()],
                    nice=False,
                ),
                axis=alt.Axis(format=time_axis_format(x_min, x_max), labelAngle=-30),
            ),
            y=alt.Y(
                "value:Q",
                title=label,
                scale=alt.Scale(domain=[y_min, y_max], zero=False, nice=False),
            ),
            detail="segment:N",
            tooltip=[
                alt.Tooltip("time_utc:N", title="Time (UTC)"),
                alt.Tooltip("value:Q", title=label, format=",.1f"),
            ],
        )
        .properties(height=320)
    )


def net_numeric_change(history: pd.DataFrame, column: str) -> float | None:
    """Difference from the first saved numeric value to the latest."""

    if history.empty or column not in history.columns:
        return None
    working = history
    column_time = time_column(history)
    if column_time is not None:
        working = history.assign(_skysafe_sort_time=_timestamps(history[column_time]))
        working = working.sort_values("_skysafe_sort_time", kind="mergesort")
    values = pd.to_numeric(working[column], errors="coerce").dropna()
    if len(values) < 2:
        return None
    return float(values.iloc[-1] - values.iloc[0])


def saved_change_table(history: pd.DataFrame) -> pd.DataFrame:
    """Format step changes so a missing value explains itself.

    The first observation has no previous point. Calculated vertical rate is
    left unset when the gap is outside 0 to 60 seconds; the altitude change
    for that step is still shown.
    """

    columns = present_change_columns(history)
    timestamp = time_column(history)
    rows: list[dict[str, object]] = []
    gaps = (
        pd.to_numeric(history["time_delta_seconds"], errors="coerce")
        if "time_delta_seconds" in history.columns
        else pd.Series(pd.NA, index=history.index)
    )
    for index, row in history.iterrows():
        record: dict[str, object] = {}
        if timestamp is not None:
            record[COLUMN_LABELS.get(timestamp, timestamp)] = format_timestamp(row.get(timestamp))
        if "time_delta_seconds" in history.columns:
            gap = gaps.loc[index]
            record["Gap (seconds)"] = "no previous observation" if pd.isna(gap) else f"{float(gap):,.1f}"
        if "altitude_change_ft" in columns:
            record["Altitude change (ft)"] = _format_saved_change(
                row.get("altitude_change_ft"),
                gaps.loc[index],
                _has_measurement(row, ("altitude_ft", "baro_altitude")),
                rate=False,
                missing_label="altitude unavailable",
            )
        if "speed_change_knots" in columns:
            record["Speed change (knots)"] = _format_saved_change(
                row.get("speed_change_knots"),
                gaps.loc[index],
                _has_measurement(row, ("speed_knots", "velocity")),
                rate=False,
                missing_label="ground speed unavailable",
            )
        if "calculated_vertical_rate_fpm" in columns:
            record["Calculated vertical rate (ft/min)"] = _format_saved_change(
                row.get("calculated_vertical_rate_fpm"),
                gaps.loc[index],
                _has_measurement(row, ("altitude_ft", "baro_altitude")),
                rate=True,
                missing_label="altitude unavailable",
            )
        rows.append(record)
    return pd.DataFrame(rows)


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


def default_data_source() -> str:
    """Use local Parquet unless SKYSAFE_DATA_SOURCE explicitly asks for Azure."""

    choice = os.getenv("SKYSAFE_DATA_SOURCE", "local").strip().lower()
    if choice in {"azure", "azure blob storage", "blob"}:
        return AZURE_SOURCE
    return LOCAL_SOURCE


def invalidate_processed_caches() -> None:
    """Drop only the processed-table caches. Other Streamlit caches stay."""

    cached_local_aircraft.clear()
    cached_azure_aircraft.clear()


@st.cache_data(ttl=DATA_CACHE_TTL)
def cached_local_aircraft(path_text: str, modified_ns: int) -> dict[str, object]:
    """Read the local Parquet file. ``modified_ns`` keeps a rewritten file fresh."""

    del modified_ns
    result = load_processed_aircraft(Path(path_text))
    updated = None
    path = Path(path_text)
    if path.is_file():
        updated = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return {
        "frame": result.frame,
        "problem": result.problem,
        "notice": result.notice,
        "loaded_at": datetime.now(timezone.utc),
        "updated_at": updated,
        "account_name": None,
        "container_name": None,
        "blob_name": None,
    }


@st.cache_data(ttl=DATA_CACHE_TTL)
def cached_azure_aircraft(account_name: str, container_name: str) -> dict[str, object]:
    """Download the processed blob. Failures stay on Azure and do not read the local file."""

    loaded_at = datetime.now(timezone.utc)
    try:
        content, updated = azure_data.download_aircraft_parquet(
            account_name=account_name,
            container_name=container_name,
        )
        frame = prepare_frame(azure_data.read_parquet_bytes(content))
    except azure_data.AzureDataError as exc:
        return {
            "frame": pd.DataFrame(),
            "problem": exc.message,
            "notice": None,
            "loaded_at": loaded_at,
            "updated_at": None,
            "account_name": account_name,
            "container_name": container_name,
            "blob_name": azure_data.PROCESSED_BLOB_NAME,
        }
    notice = None
    if frame.empty:
        notice = "aircraft.parquet contains no observations."
    return {
        "frame": frame,
        "problem": None,
        "notice": notice,
        "loaded_at": loaded_at,
        "updated_at": updated,
        "account_name": account_name,
        "container_name": container_name,
        "blob_name": azure_data.PROCESSED_BLOB_NAME,
    }


def load_selected_source(source: str) -> dict[str, object]:
    """Load the sidebar's source and copy the cached frame before display."""

    if source == AZURE_SOURCE:
        account, container = azure_data.storage_settings()
        payload = dict(cached_azure_aircraft(account, container))
    else:
        modified_ns = PROCESSED_PATH.stat().st_mtime_ns if PROCESSED_PATH.is_file() else 0
        payload = dict(cached_local_aircraft(str(PROCESSED_PATH), modified_ns))
        payload["source"] = LOCAL_SOURCE
        return _copy_frame(payload)
    payload["source"] = AZURE_SOURCE
    return _copy_frame(payload)


def _copy_frame(payload: dict[str, object]) -> dict[str, object]:
    frame = payload.get("frame")
    if isinstance(frame, pd.DataFrame):
        payload["frame"] = frame.copy()
    return payload


def _select_data_source() -> str:
    options = [LOCAL_SOURCE, AZURE_SOURCE]
    default = default_data_source()
    source = st.sidebar.radio(
        "Data Source",
        options,
        index=options.index(default),
        key="skysafe_data_source",
    )
    st.sidebar.caption(f"Selected source: {source}")
    if st.sidebar.button("Refresh Data", key="refresh_processed_data"):
        invalidate_processed_caches()
    return source


def main() -> None:
    st.set_page_config(page_title="SkySafe", layout="wide")
    source = _select_data_source()
    loaded = load_selected_source(source)
    _show_source_details(loaded)

    st.title("SkySafe")
    st.caption(
        "Saved OpenSky observations for Palm Beach County. "
        "The sidebar chooses a local Parquet file or the processed blob in Azure. "
        "Markers and charts are stored observations, not a live track. "
        "SkySafe is not a real-time aviation safety system. "
        "An anomaly score is an experimental rank, not a probability of an emergency."
    )

    config, config_error = _load_config()
    if config_error:
        st.warning(f"Configuration error: {config_error}")

    _show_processed_dashboard(config, loaded, source, config_error)


def _show_source_details(loaded: dict[str, object]) -> None:
    source = str(loaded.get("source") or LOCAL_SOURCE)
    if source == AZURE_SOURCE:
        st.sidebar.markdown("**Azure Blob Storage**")
        st.sidebar.write(f"Storage account: {loaded.get('account_name')}")
        st.sidebar.write(f"Container: {loaded.get('container_name')}")
        st.sidebar.write(f"Blob: {loaded.get('blob_name')}")
    else:
        st.sidebar.markdown("**Local Parquet**")
        st.sidebar.write(f"File: {PROCESSED_PATH.relative_to(PROJECT_ROOT)}")
    st.sidebar.write(f"Data updated: {format_timestamp(loaded.get('updated_at'))}")
    st.sidebar.write(f"Dashboard loaded: {format_timestamp(loaded.get('loaded_at'))}")


def _show_processed_dashboard(
    config: OpenSkyConfig | None,
    loaded: dict[str, object],
    source: str,
    config_error: str | None,
) -> None:
    frame = loaded.get("frame")
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame()
    problem = loaded.get("problem")
    notice = loaded.get("notice")
    if isinstance(problem, str) and problem:
        st.error(problem)
        st.info("The summary, map, and aircraft history need a readable Parquet file.")
        return

    now = datetime.now(timezone.utc)
    summary = observation_summary(frame)
    st.sidebar.write(f"Observations loaded: {summary['observations']:,}")
    st.sidebar.write(f"Unique aircraft: {summary['unique_aircraft']:,}")

    if not summary["has_icao24"] and not frame.empty:
        st.warning("This file has no ICAO24 column, so aircraft cannot be counted or selected.")
    if isinstance(notice, str) and notice:
        st.info(notice)
    if frame.empty:
        return

    overview, history, anomaly, explorer = st.tabs(
        ["Overview", "Aircraft History", "Anomaly Analysis", "Data Explorer"]
    )
    with overview:
        _show_overview(frame, config, loaded, summary, now)
    with history:
        _show_aircraft_history(frame, now)
    with anomaly:
        from dashboard.anomaly_view import render_anomaly_section

        # Score the loaded table. This does not train a model.
        render_anomaly_section(
            frame,
            loaded.get("updated_at"),
            None if config is None else config.bounding_box,
        )
    with explorer:
        _show_data_explorer(frame, config, config_error, source)


def _show_overview(
    frame: pd.DataFrame,
    config: OpenSkyConfig | None,
    loaded: dict[str, object],
    summary: dict[str, object],
    now: datetime,
) -> None:
    unique, observations, latest = st.columns(3)
    unique.metric("Unique aircraft (ICAO24)", f"{summary['unique_aircraft']:,}")
    observations.metric("Observations", f"{summary['observations']:,}")
    latest.metric("Latest observation", format_timestamp(summary["latest"]))
    st.info(status_message(summary["latest"], now))
    source_name = str(loaded.get("source") or LOCAL_SOURCE)
    st.caption(
        f"Source: {source_name}. "
        f"Data updated: {format_timestamp(loaded.get('updated_at'))}. "
        f"Dashboard loaded this copy: {format_timestamp(loaded.get('loaded_at'))}. "
        "Refresh Data reloads the selected source. This page does not follow aircraft live."
    )
    _show_map(frame, config)


def _show_map(frame: pd.DataFrame, config: OpenSkyConfig | None) -> None:
    st.subheader("Saved positions")
    if config is not None:
        box = config.bounding_box
        st.caption(
            f"Collection box: latitude {box.lamin} to {box.lamax}, "
            f"longitude {box.lomin} to {box.lomax}. "
            "The camera is fitted to that box. "
            "Belle Glade is inside the western side of the box. "
            "Clewiston is west of longitude -80.89 and is outside the collection area. "
            "Markers are stored positions, not a live track, and they are not connected into a flight path."
        )
    else:
        st.caption(
            "Markers are stored positions, not a live track, and they are not connected into a flight path."
        )
    if "latitude" not in frame.columns or "longitude" not in frame.columns:
        st.warning("This file has no latitude and longitude columns, so there is no map.")
        return

    mode = st.segmented_control(
        "Map mode",
        ["Latest snapshot", "Observation density", "Historical latest positions"],
        default="Latest snapshot",
        required=True,
        key="overview_map_mode",
    )
    stamps = snapshot_timestamps(frame)
    if mode != "Latest snapshot":
        frame = _apply_overview_dates(frame, stamps)
        stamps = snapshot_timestamps(frame)

    if mode == "Observation density":
        _show_density_map(frame, config)
        return
    if mode == "Historical latest positions":
        positions = latest_known_positions(frame)
        st.caption(
            "Each marker is the newest saved position in the selected snapshot dates for that aircraft. "
            "This is historical data, not live tracking."
        )
    else:
        if not stamps.notna().any():
            st.warning(
                "This table has no snapshot timestamp in observed_at or time, "
                "so the latest snapshot cannot be selected without using position time."
            )
            return
        positions = latest_snapshot_positions(frame)
        latest = snapshot_timestamps(frame).max()
        st.caption(
            f"Latest processed snapshot: {format_timestamp(latest)}. "
            "The snapshot clock is the collection time, not the newest aircraft position time. "
            "This is not live tracking."
        )

    omitted = missing_coordinate_count(frame)
    if positions.empty:
        st.warning("No observations in this map mode have usable latitude and longitude.")
    else:
        _render_saved_map(positions, None if config is None else config.bounding_box)
        st.caption(f"{len(positions):,} positions are drawn. The table and CSV export are on Data Explorer.")
    if omitted:
        st.caption(
            f"{omitted} observations in this view were left off the map because latitude or longitude "
            "was missing or invalid."
        )


def _apply_overview_dates(frame: pd.DataFrame, stamps: pd.Series) -> pd.DataFrame:
    valid = stamps.dropna()
    if valid.empty:
        return frame
    start_default = valid.min().date()
    end_default = valid.max().date()
    selected = st.date_input(
        "Snapshot dates",
        value=(end_default, end_default),
        min_value=start_default,
        max_value=end_default,
        key="overview_snapshot_dates",
        help="Filters by the snapshot collection date in UTC. The default is the latest date.",
    )
    if isinstance(selected, tuple) and len(selected) == 2:
        return filter_snapshot_dates(frame, selected[0], selected[1])
    if not isinstance(selected, tuple):
        return filter_snapshot_dates(frame, selected, selected)
    return frame


def _show_density_map(frame: pd.DataFrame, config: OpenSkyConfig | None) -> None:
    st.caption(
        "Hexes count saved positions in the selected snapshot dates. "
        "A darker hex has more stored observations. This is not live traffic density."
    )
    points = frame.dropna(subset=["latitude", "longitude"]).copy() if {"latitude", "longitude"}.issubset(frame.columns) else frame.iloc[0:0]
    if not points.empty:
        usable = points["latitude"].between(-90, 90) & points["longitude"].between(-180, 180)
        points = points.loc[usable, ["latitude", "longitude"]]
    if points.empty:
        st.warning("No observations in the selected dates have usable coordinates.")
        return
    layers: list[pdk.Layer] = []
    if config is not None:
        layers.append(bounding_polygon_layer(config.bounding_box))
    layers.append(
        pdk.Layer(
            "HexagonLayer",
            data=points,
            get_position="[longitude, latitude]",
            radius=900,
            extruded=False,
            pickable=True,
            coverage=0.9,
            auto_highlight=True,
        )
    )
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=map_view_state(None if config is None else config.bounding_box),
        map_provider="carto",
        map_style="light",
        tooltip={"text": "Saved observations: {elevationValue}"},
    )
    st.pydeck_chart(
        deck,
        height=MAP_PIXEL_HEIGHT,
        width=MAP_PIXEL_WIDTH,
        alt="Historical density of saved aircraft positions",
    )
    st.caption(f"{len(points)} saved positions are included in the density grid.")
    if config is not None:
        st.caption("The monitored box is the same Palm Beach bounding box used for collection.")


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
        index=0,
        help="Search by callsign or ICAO24. The count is the number of saved rows. The default is the aircraft with the most saved observations.",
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
    count_column, latest_column = st.columns(2)
    count_column.metric("Saved observations", f"{len(history)}")
    latest_column.metric("Latest observation", format_timestamp(observed))
    st.caption(
        f"{selected_label} was last saved {format_age(observed, now)} before this page loaded. "
        "The count is the number of saved rows for this aircraft."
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
    net_change = net_numeric_change(history, column)
    if net_change is not None:
        st.caption(f"From the first saved value to the latest: {net_change:,.1f}.")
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
            st.altair_chart(history_chart(part, label), width="stretch")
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
        "The first observation has no previous point. "
        "Altitude change and speed change are the difference from the previous saved position. "
        "Calculated vertical rate is stored only when that gap is greater than 0 seconds "
        "and at most 60 seconds. A missing vertical rate does not remove the altitude change. "
        "These columns describe the saved track. They are not a safety judgment."
    )
    st.dataframe(saved_change_table(history), width="stretch", hide_index=True)


def _show_data_explorer(
    frame: pd.DataFrame,
    config: OpenSkyConfig | None,
    config_error: str | None,
    source: str,
) -> None:
    st.subheader("Processed observations")
    st.caption(
        f"{len(frame):,} saved rows. "
        "Latitude and longitude are shown to five decimal places. "
        "This table is the loaded dataset, not a live feed."
    )
    columns = [column for column in LATEST_TABLE_COLUMNS if column in frame.columns]
    display = _display_table(frame, columns) if columns else frame.copy()
    st.dataframe(display, width="stretch", hide_index=True, alt="Processed aircraft observations")
    st.download_button(
        "Download processed observations",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name="skysafe_processed_observations.csv",
        mime="text/csv",
        key="processed_csv",
    )
    st.subheader("Local raw JSON preview")
    if source == AZURE_SOURCE:
        st.caption(
            "This preview reads a JSON file on this computer. "
            "It is not the Azure processed dataset and it does not read the raw-aircraft container."
        )
    else:
        st.caption(
            "This preview reads the newest local raw JSON file. "
            "It is separate from the processed Parquet table."
        )
    _show_raw_snapshot(config, config_error)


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
    positions = latest_known_positions(frame)
    if not positions.empty:
        st.markdown("**Positions in the raw snapshot**")
        st.caption("These are saved coordinates from that file, shown on the same Palm Beach County view.")
        _render_saved_map(positions, config.bounding_box)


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
        elif column in {"latitude", "longitude"}:
            numbers = pd.to_numeric(table[column], errors="coerce")
            table[column] = numbers.map(lambda value: "" if pd.isna(value) else f"{float(value):.5f}")
        elif pd.api.types.is_numeric_dtype(table[column]) and not pd.api.types.is_bool_dtype(
            table[column]
        ):
            numbers = pd.to_numeric(table[column], errors="coerce")
            table[column] = numbers.map(lambda value: "" if pd.isna(value) else f"{float(value):,.1f}")
    return table.rename(columns={column: COLUMN_LABELS.get(column, column) for column in table.columns})


def _write_latest_values(row: pd.Series) -> None:
    altitude = first_present(pd.DataFrame([row]), ALTITUDE_FIELDS)
    speed = first_present(pd.DataFrame([row]), SPEED_FIELDS)
    altitude_text = "unavailable"
    speed_text = "unavailable"
    if altitude is not None:
        altitude_text = f"{_format_number(row.get(altitude[0]))} {_measurement_unit(altitude[1])}"
    if speed is not None:
        speed_text = f"{_format_number(row.get(speed[0]))} {_measurement_unit(speed[1])}"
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


def _render_saved_map(positions: pd.DataFrame, box: object | None) -> None:
    markers = map_marker_frame(positions)
    if markers.empty:
        st.warning("No observations have usable latitude and longitude.")
        return
    if box is not None:
        st.caption("The outline is the monitored bounding box. Markers are saved aircraft positions.")
    st.pydeck_chart(
        saved_position_deck(markers, box),
        height=MAP_PIXEL_HEIGHT,
        width=MAP_PIXEL_WIDTH,
        alt="Saved aircraft positions inside the monitored bounding box",
    )


def _measurement_text(row: dict[str, object], fields: tuple[tuple[str, str], ...]) -> str:
    for column, unit in fields:
        if column not in row:
            continue
        value = pd.to_numeric(row.get(column), errors="coerce")
        if pd.notna(value):
            return f"{float(value):,.1f} {unit}"
    return "unavailable"


def _has_measurement(row: pd.Series, columns: tuple[str, ...]) -> bool:
    for column in columns:
        if column not in row.index:
            continue
        if pd.notna(pd.to_numeric(row.get(column), errors="coerce")):
            return True
    return False


def _format_saved_change(
    value: object,
    gap_seconds: object,
    measurement_present: bool,
    *,
    rate: bool,
    missing_label: str,
) -> str:
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.notna(numeric):
        return f"{float(numeric):,.1f}"
    gap = pd.to_numeric(gap_seconds, errors="coerce")
    if pd.isna(gap):
        return "no previous observation"
    if not measurement_present:
        return missing_label
    if rate and not (float(gap) > 0 and float(gap) <= 60):
        return "gap outside 0 to 60 seconds"
    return "unavailable"


def _measurement_unit(label: str) -> str:
    """Return the unit inside a column label such as ``Altitude (ft)``."""

    start = label.rfind("(")
    end = label.rfind(")")
    if start >= 0 and end > start:
        return label[start + 1 : end]
    return label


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
