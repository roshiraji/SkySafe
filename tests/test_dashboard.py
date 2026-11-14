"""Tests for the processed-data dashboard helpers. No network calls."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.app import (  # noqa: E402
    MAP_CENTER_LATITUDE,
    MAP_CENTER_LONGITUDE,
    MAP_ZOOM,
    PROCESSED_PATH,
    TRACK_GAP_SECONDS,
    aircraft_choices,
    aircraft_history,
    format_age,
    format_timestamp,
    history_chart,
    latest_known_positions,
    load_processed_aircraft,
    map_marker_frame,
    missing_coordinate_count,
    net_numeric_change,
    observation_summary,
    padded_domain,
    present_change_columns,
    saved_change_table,
    saved_position_deck,
    status_message,
    time_series_frame,
)

NOW = datetime(2026, 11, 13, 2, 22, 52, tzinfo=timezone.utc)
LATEST = pd.Timestamp("2026-11-13T00:22:52Z")


def _history_frame() -> pd.DataFrame:
    times = pd.to_datetime(
        [
            "2026-11-13T00:00:00Z",
            "2026-11-13T00:10:00Z",
            "2026-11-13T00:41:00Z",
            "2026-11-13T00:00:00Z",
            "2026-11-13T00:05:00Z",
        ],
        utc=True,
    )
    return pd.DataFrame(
        {
            "icao24": ["aaa111", "aaa111", "aaa111", "bbb222", "bbb222"],
            "callsign": ["N100", None, "N100", " ", "TEST1"],
            "latitude": [26.5, 26.6, 26.6, 26.7, None],
            "longitude": [-80.2, -80.3, -80.3, -80.4, -80.5],
            "observed_at": times,
            "altitude_ft": [1000.0, 1100.0, None, 2000.0, 2100.0],
            "speed_knots": [120.0, 130.0, 140.0, 90.0, 95.0],
            "altitude_change_ft": [None, 100.0, None, None, 50.0],
            "speed_change_knots": [None, 10.0, 10.0, None, 5.0],
            "calculated_vertical_rate_fpm": [None, 10.0, None, None, None],
        }
    )


def test_missing_parquet_is_a_notice(tmp_path: Path) -> None:
    result = load_processed_aircraft(tmp_path / "aircraft.parquet")

    assert result.frame.empty
    assert result.problem is None
    assert result.notice is not None
    assert "aircraft.parquet" in result.notice


def test_empty_parquet_table_is_a_notice(tmp_path: Path) -> None:
    path = tmp_path / "aircraft.parquet"
    pd.DataFrame(columns=["icao24", "latitude", "longitude"]).to_parquet(path, index=False)

    result = load_processed_aircraft(path)

    assert result.frame.empty
    assert result.problem is None
    assert result.notice is not None
    assert "no observations" in result.notice


def test_blank_and_invalid_parquet_files_are_problems(tmp_path: Path) -> None:
    blank = tmp_path / "blank.parquet"
    blank.write_bytes(b"")
    invalid = tmp_path / "notes.parquet"
    invalid.write_text("not a parquet file", encoding="utf-8")

    blank_result = load_processed_aircraft(blank)
    invalid_result = load_processed_aircraft(invalid)

    assert blank_result.frame.empty and blank_result.problem
    assert invalid_result.frame.empty and invalid_result.problem
    assert invalid_result.notice is None


def test_load_counts_aircraft_and_coerces_coordinates(tmp_path: Path) -> None:
    path = tmp_path / "aircraft.parquet"
    pd.DataFrame(
        {
            "icao24": ["aaa111", "aaa111", "bbb222"],
            "callsign": [" N100 ", "N100", None],
            "latitude": ["26.5", None, "26.8"],
            "longitude": ["-80.1", "-80.2", "-80.4"],
            "observed_at": pd.to_datetime(
                ["2026-11-13T00:00:00Z", "2026-11-13T00:01:00Z", "2026-11-13T00:02:00Z"],
                utc=True,
            ),
        }
    ).to_parquet(path, index=False)

    result = load_processed_aircraft(path)
    summary = observation_summary(result.frame)

    assert result.problem is None
    assert summary["unique_aircraft"] == 2
    assert summary["observations"] == 3
    assert format_timestamp(summary["latest"]) == "2026-11-13 00:02:00 UTC"
    assert result.frame["latitude"].tolist()[0] == pytest.approx(26.5)
    assert result.frame.loc[0, "callsign"] == "N100"


def test_summary_handles_a_table_without_identifiers() -> None:
    summary = observation_summary(pd.DataFrame({"latitude": [1.0]}))

    assert summary["unique_aircraft"] == 0
    assert summary["observations"] == 1
    assert summary["latest"] is None
    assert summary["has_icao24"] is False


def test_latest_positions_drop_missing_coordinates_and_duplicates() -> None:
    frame = _history_frame()
    same_place = pd.DataFrame(
        {
            "icao24": ["ccc333", "ccc333", "ddd444"],
            "latitude": [26.9, 26.9, 26.9],
            "longitude": [-80.1, -80.1, -80.1],
            "observed_at": pd.to_datetime(
                ["2026-11-13T00:00:00Z", "2026-11-13T00:20:00Z", "2026-11-13T00:20:00Z"],
                utc=True,
            ),
        }
    )
    positions = latest_known_positions(pd.concat([frame, same_place], ignore_index=True))

    by_aircraft = positions.set_index("icao24")
    assert set(by_aircraft.index) == {"aaa111", "bbb222", "ccc333", "ddd444"}
    assert by_aircraft.loc["aaa111", "latitude"] == pytest.approx(26.6)
    assert by_aircraft.loc["bbb222", "latitude"] == pytest.approx(26.7)
    assert len(positions) == 4
    assert positions["latitude"].notna().all()
    assert positions["longitude"].notna().all()


def test_latest_positions_reject_invalid_coordinates() -> None:
    frame = pd.DataFrame(
        {
            "icao24": ["aaa111", "bbb222", "ccc333"],
            "latitude": [91.0, "north", 26.4],
            "longitude": [-80.0, -80.0, -80.2],
        }
    )

    positions = latest_known_positions(frame)

    assert positions["icao24"].tolist() == ["ccc333"]
    assert missing_coordinate_count(frame) == 2
    assert missing_coordinate_count(pd.DataFrame({"icao24": ["aaa111"]})) is None
    assert latest_known_positions(pd.DataFrame({"icao24": ["aaa111"]})).empty


def test_aircraft_choices_use_callsign_and_icao24() -> None:
    choices = aircraft_choices(_history_frame())

    assert choices == [("N100 (aaa111)", "aaa111"), ("TEST1 (bbb222)", "bbb222")]


def test_history_keeps_the_latest_row_for_a_duplicate_timestamp() -> None:
    frame = pd.DataFrame(
        {
            "icao24": ["aaa111", "aaa111"],
            "observed_at": pd.to_datetime(
                ["2026-11-13T00:00:00Z", "2026-11-13T00:00:00Z"],
                utc=True,
            ),
            "altitude_ft": [1000.0, 1500.0],
        }
    )

    history = aircraft_history(frame, "aaa111")

    assert len(history) == 1
    assert history.loc[0, "altitude_ft"] == pytest.approx(1500.0)


def test_time_series_breaks_large_gaps_and_drops_missing_values() -> None:
    frame = _history_frame()
    series = time_series_frame(
        aircraft_history(frame, "aaa111"),
        "altitude_ft",
        gap_seconds=TRACK_GAP_SECONDS,
    )

    assert series["segment"].tolist() == ["Segment 1", "Segment 1"]
    assert series["value"].tolist() == [1000.0, 1100.0]

    speed = time_series_frame(aircraft_history(frame, "aaa111"), "speed_knots")
    assert speed["segment"].tolist() == ["Segment 1", "Segment 1", "Segment 2"]
    assert speed["value"].tolist() == [120.0, 130.0, 140.0]


def test_time_series_keeps_a_gap_of_exactly_thirty_minutes_together() -> None:
    frame = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(
                ["2026-11-13T00:00:00Z", "2026-11-13T00:30:00Z"],
                utc=True,
            ),
            "altitude_ft": [1000.0, 1200.0],
        }
    )

    series = time_series_frame(frame, "altitude_ft")

    assert series["segment"].nunique() == 1


def test_time_series_omits_duplicate_timestamps_and_missing_columns() -> None:
    frame = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(
                ["2026-11-13T00:00:00Z", "2026-11-13T00:00:00Z"],
                utc=True,
            ),
            "speed_knots": [80.0, 88.0],
        }
    )

    series = time_series_frame(frame, "speed_knots")

    assert series["value"].tolist() == [88.0]
    assert time_series_frame(frame, "altitude_ft").empty
    assert time_series_frame(pd.DataFrame(), "altitude_ft").empty


def test_change_columns_are_reported_only_when_present() -> None:
    frame = _history_frame().drop(columns=["calculated_vertical_rate_fpm"])

    assert present_change_columns(frame) == ["altitude_change_ft", "speed_change_knots"]
    assert present_change_columns(pd.DataFrame({"icao24": ["aaa111"]})) == []


def test_map_stays_on_palm_beach_and_does_not_invent_positions() -> None:
    positions = pd.DataFrame(
        {
            "icao24": ["adea26", "bad", "n123"],
            "callsign": ["AAL2205", "NOPE", None],
            "latitude": [26.6241, 95.0, 26.7],
            "longitude": [-80.1154, -80.2, -80.2],
            "altitude_ft": [16075.0, 1000.0, None],
            "speed_knots": [354.1, 100.0, 90.0],
        }
    )

    markers = map_marker_frame(positions)
    deck = saved_position_deck(markers)

    assert markers["icao24"].tolist() == ["adea26", "n123"]
    assert MAP_CENTER_LATITUDE == 26.7
    assert MAP_CENTER_LONGITUDE == -80.2
    assert deck.initial_view_state.latitude == MAP_CENTER_LATITUDE
    assert deck.initial_view_state.longitude == MAP_CENTER_LONGITUDE
    assert deck.initial_view_state.zoom == MAP_ZOOM
    assert markers.loc[0, "callsign"] == "AAL2205"
    assert markers.loc[0, "altitude"] == "16,075.0 ft"
    assert markers.loc[0, "ground_speed"] == "354.1 knots"
    assert markers.loc[1, "callsign"] == "no callsign"
    assert markers.loc[1, "altitude"] == "unavailable"
    assert not ((markers["latitude"] == MAP_CENTER_LATITUDE) & (markers["longitude"] == MAP_CENTER_LONGITUDE) & (markers["icao24"] == "center")).any()


def test_history_chart_marks_points_and_avoids_a_zero_baseline() -> None:
    series = pd.DataFrame(
        {
            "time": pd.to_datetime(
                ["2026-11-13T01:22:14Z", "2026-11-13T01:24:07Z"],
                utc=True,
            ),
            "value": [18500.0, 16075.0],
            "segment": ["Segment 1", "Segment 1"],
        }
    )

    low, high = padded_domain(series["value"], minimum_pad=100)
    chart = history_chart(series, "Altitude (ft)")
    spec = chart.to_dict()

    assert low > 15000
    assert high < 20000
    assert spec["mark"]["type"] == "line"
    assert spec["mark"]["point"]
    assert spec["encoding"]["y"]["scale"]["zero"] is False
    assert spec["encoding"]["y"]["scale"]["domain"][0] > 10000
    assert spec["encoding"]["x"]["scale"]["type"] == "utc"
    tooltip_fields = {item["field"] for item in spec["encoding"]["tooltip"]}
    assert "time_utc" in tooltip_fields
    assert net_numeric_change(
        pd.DataFrame({"observed_at": series["time"], "altitude_ft": series["value"]}),
        "altitude_ft",
    ) == pytest.approx(-2425.0)


def test_change_table_keeps_altitude_change_when_vertical_rate_is_blank() -> None:
    history = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(
                [
                    "2026-11-13T01:22:14Z",
                    "2026-11-13T01:22:28Z",
                    "2026-11-13T01:23:47Z",
                ],
                utc=True,
            ),
            "altitude_ft": [18500.0, 18200.0, 16500.0],
            "time_delta_seconds": [None, 13.0, 78.0],
            "altitude_change_ft": [None, -300.0, -1650.0],
            "speed_change_knots": [None, -0.3, -23.9],
            "calculated_vertical_rate_fpm": [None, -1384.6, None],
        }
    )

    table = saved_change_table(history)

    assert table.loc[0, "Altitude change (ft)"] == "no previous observation"
    assert table.loc[1, "Altitude change (ft)"] == "-300.0"
    assert table.loc[2, "Altitude change (ft)"] == "-1,650.0"
    assert table.loc[2, "Calculated vertical rate (ft/min)"] == "gap outside 0 to 60 seconds"
    assert table.loc[1, "Calculated vertical rate (ft/min)"] == "-1,384.6"


def test_saved_aal2205_altitude_changes_when_present() -> None:
    result = load_processed_aircraft(PROCESSED_PATH)
    if result.frame.empty or "icao24" not in result.frame.columns:
        return
    history = aircraft_history(result.frame, "adea26")
    if len(history) < 2 or "altitude_change_ft" not in history.columns:
        return

    table = saved_change_table(history)
    altitude = table["Altitude change (ft)"].tolist()

    assert altitude[0] == "no previous observation"
    assert any(value.startswith("-") or value[:1].isdigit() for value in altitude[1:])


def test_status_message_distinguishes_saved_positions_from_live_tracking() -> None:
    message = status_message(LATEST, NOW)

    assert "latest known positions" in message
    assert "not a real-time track" in message
    assert "2026-11-13 00:22:52 UTC" in message
    assert "Data age: 2 hours." in message
    assert "dangerous" not in message.casefold()
    assert "crash" not in message.casefold()


def test_format_age_handles_missing_short_and_future_times() -> None:
    assert format_age(None, NOW) == "unknown"
    assert format_age(NOW, NOW) == "0 seconds"
    assert format_age(datetime(2026, 11, 13, 2, 17, 52, tzinfo=timezone.utc), NOW) == "5 minutes"
    assert format_age(datetime(2026, 11, 13, 3, 0, tzinfo=timezone.utc), NOW).startswith("ahead")


def test_dashboard_source_does_not_label_aircraft_as_dangerous() -> None:
    source = (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8").casefold()

    for word in ("dangerous", "crash", "collision", "threat", "hazard"):
        assert word not in source
    assert "anomaly detection is not implemented" in source


def test_readme_includes_powershell_dashboard_launch() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "```powershell" in readme
    assert "streamlit run dashboard/app.py" in readme
    assert "data/processed/aircraft.parquet" in readme


def test_project_parquet_loads_when_present() -> None:
    result = load_processed_aircraft(PROCESSED_PATH)

    assert result.problem is None
    if result.frame.empty:
        assert result.notice
        return
    summary = observation_summary(result.frame)
    positions = latest_known_positions(result.frame)
    assert summary["observations"] == len(result.frame)
    assert summary["unique_aircraft"] >= 1
    assert summary["latest"] is not None
    assert positions["icao24"].is_unique
    assert present_change_columns(result.frame) == list(
        (
            "altitude_change_ft",
            "speed_change_knots",
            "calculated_vertical_rate_fpm",
        )
    )


def test_dashboard_app_runs() -> None:
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    before = os.environ.copy()
    try:
        app = AppTest.from_file(ROOT / "dashboard" / "app.py", default_timeout=60)
        app.run()
    finally:
        os.environ.clear()
        os.environ.update(before)

    assert not app.exception
    assert app.title[0].value == "SkySafe"
    visible = " ".join(
        element.value
        for collection in (app.markdown, app.caption, app.info, app.warning, app.error, app.metric)
        for element in collection
    ).casefold()
    assert "real-time" in visible
    assert "anomaly detection is not implemented" in visible
    assert "dangerous" not in visible
    assert "crash" not in visible
