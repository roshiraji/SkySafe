"""Display-time conversions for the Streamlit dashboard.

Stored observations stay in UTC. These helpers change only the clock time
shown on the page, the calendar dates used by filters, and the timestamp
columns written into CSV exports.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

EASTERN_ZONE = "America/New_York"
UTC_ZONE = "UTC"
DEFAULT_DISPLAY_ZONE = EASTERN_ZONE
DISPLAY_ZONE_LABELS = {
    "Eastern Time (America/New_York)": EASTERN_ZONE,
    "UTC": UTC_ZONE,
}
DISPLAY_ZONE_KEY = "display_time_zone"


def zone_name(zone: str) -> str:
    """Short name used in axis titles and filter labels."""

    if zone == UTC_ZONE:
        return "UTC"
    return "Eastern Time"


def active_display_zone() -> str:
    """Return the sidebar selection, or Eastern Time when no widget is present."""

    try:
        import streamlit as st

        label = st.session_state.get(DISPLAY_ZONE_KEY)
    except Exception:
        return DEFAULT_DISPLAY_ZONE
    if isinstance(label, str) and label in DISPLAY_ZONE_LABELS:
        return DISPLAY_ZONE_LABELS[label]
    return DEFAULT_DISPLAY_ZONE


def as_utc(value: object) -> pd.Timestamp:
    """Interpret a dashboard timestamp as UTC without changing its instant."""

    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize(UTC_ZONE)
    return stamp.tz_convert(UTC_ZONE)


def format_timestamp(value: object, zone: str | None = None) -> str:
    """Format one instant in the selected zone, or ``unavailable`` when missing."""

    if value is None or pd.isna(value):
        return "unavailable"
    selected = zone or active_display_zone()
    local = as_utc(value).tz_convert(selected)
    return local.strftime("%Y-%m-%d %H:%M:%S %Z")


def zoned_date(value: object, zone: str | None = None) -> date:
    """Calendar date of an instant in the selected zone."""

    selected = zone or active_display_zone()
    return as_utc(value).tz_convert(selected).date()


def inclusive_zone_window(
    start_date: object,
    end_date: object,
    zone: str | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Inclusive calendar dates in ``zone``, returned as a half-open UTC interval.

    Midnight at each boundary is interpreted in the selected zone, including
    the 23-hour spring-forward day and the 25-hour fall-back day. The returned
    timestamps are UTC instants for comparison with stored columns.
    """

    selected = zone or active_display_zone()
    start = _midnight(start_date, selected)
    end = _midnight(end_date, selected)
    if end < start:
        start, end = end, start
    # The next calendar midnight, not 24 elapsed hours. A spring-forward day
    # is 23 hours and a fall-back day is 25 hours.
    following = _midnight(end.tz_convert(selected).date() + pd.Timedelta(days=1), selected)
    return start.tz_convert(UTC_ZONE), following.tz_convert(UTC_ZONE)


def clock_time(stamps: pd.Series, zone: str | None = None) -> pd.Series:
    """Naive clock times for a chart axis.

    The values carry the selected zone's wall time and are plotted on a UTC
    scale so the viewer's browser does not apply a second offset. Ordering of
    distinct clock times follows the UTC order except during the repeated hour
    when clocks fall back.
    """

    selected = zone or active_display_zone()
    utc = pd.to_datetime(stamps, utc=True, errors="coerce")
    return utc.dt.tz_convert(selected).dt.tz_localize(None)


def timestamp_export_columns(stamps: pd.Series, label: str) -> dict[str, pd.Series]:
    """UTC and Eastern Time strings for one timestamp column."""

    return {
        f"{label} (UTC)": stamps.map(lambda value: format_timestamp(value, UTC_ZONE)),
        f"{label} (Eastern Time)": stamps.map(lambda value: format_timestamp(value, EASTERN_ZONE)),
    }


def _midnight(value: object, zone: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(zone).tz_localize(None)
    return stamp.normalize().tz_localize(zone)
