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
    bounding_ring,
    fit_bounding_zoom,
    map_view_state,
    PROCESSED_PATH,
    TRACK_GAP_SECONDS,
    aircraft_choices,
    aircraft_history,
    aircraft_history_deck,
    aircraft_history_markers,
    filter_history_dates,
    filter_snapshot_dates,
    format_age,
    format_timestamp,
    history_chart,
    latest_known_positions,
    numeric_level_stats,
    latest_snapshot_positions,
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
    _display_table,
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
    assert format_timestamp(summary["latest"]) == "2026-11-12 19:02:00 EST"
    assert format_timestamp(summary["latest"], "UTC") == "2026-11-13 00:02:00 UTC"
    assert result.frame.loc[2, "observed_at"] == pd.Timestamp("2026-11-13T00:02:00Z")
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

    assert choices[0][1] == "aaa111"
    assert choices[0][0].startswith("N100 (aaa111)")
    assert "3 observations" in choices[0][0]
    assert choices[1][0].startswith("TEST1 (bbb222)")
    assert "2 observations" in choices[1][0]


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
    view = map_view_state(None)

    assert markers["icao24"].tolist() == ["adea26", "n123"]
    assert deck.initial_view_state.latitude == pytest.approx(view.latitude)
    assert deck.initial_view_state.longitude == pytest.approx(view.longitude)
    assert deck.initial_view_state.zoom == pytest.approx(view.zoom)
    assert "[longitude, latitude]" in str(deck.layers[-1].get_position)
    assert "[latitude, longitude]" not in str(deck.layers[-1].get_position)
    assert markers.loc[0, "callsign"] == "AAL2205"
    assert markers.loc[0, "altitude"] == "16,075.0 ft"
    assert markers.loc[0, "ground_speed"] == "354.1 knots"
    assert markers.loc[1, "callsign"] == "no callsign"
    assert markers.loc[1, "altitude"] == "unavailable"
    assert not ((markers["latitude"] == view.latitude) & (markers["longitude"] == view.longitude) & (markers["icao24"] == "center")).any()


def test_map_polygon_uses_longitude_then_latitude_and_fits_the_box() -> None:
    from ingestion.opensky_client import BoundingBox

    box = BoundingBox(lamin=26.32, lomin=-80.89, lamax=26.99, lomax=-80.03)
    ring = bounding_ring(box)
    deck = saved_position_deck(
        pd.DataFrame(
            {
                "latitude": [26.7],
                "longitude": [-80.4],
                "callsign": ["TEST"],
                "icao24": ["abc123"],
                "altitude": "1,000.0 ft",
                "ground_speed": "200.0 knots",
            }
        ),
        box,
    )

    assert ring == [
        [box.lomin, box.lamin],
        [box.lomax, box.lamin],
        [box.lomax, box.lamax],
        [box.lomin, box.lamax],
    ]
    assert deck.layers[0].data[0]["coordinates"] == ring
    assert "[longitude, latitude]" in str(deck.layers[1].get_position)
    assert "[latitude, longitude]" not in str(deck.layers[1].get_position)
    assert deck.initial_view_state.latitude == pytest.approx((box.lamin + box.lamax) / 2)
    assert deck.initial_view_state.longitude == pytest.approx((box.lomin + box.lomax) / 2)
    # Deck.gl's world is 512 pixels at zoom 0. This zoom keeps the full box
    # inside the fixed chart; the previous 256-pixel formula returned 9.8 and
    # clipped the coast and the northern and southern boundaries.
    assert fit_bounding_zoom(box.lamin, box.lamax, box.lomin, box.lomax) == pytest.approx(8.8)


def test_coordinates_keep_five_decimals_and_large_numbers_use_separators() -> None:
    table = _display_table(
        pd.DataFrame({"latitude": [26.68451], "longitude": [-80.66761], "altitude_ft": [12500]}),
        ["latitude", "longitude", "altitude_ft"],
    )

    assert table.iloc[0]["Latitude"] == "26.68451"
    assert table.iloc[0]["Longitude"] == "-80.66761"
    assert table.iloc[0]["Altitude (ft)"] == "12,500.0"


def _chart_layers(chart: object) -> list[object]:
    layer = getattr(chart, "layer", None)
    if layer:
        return list(layer)
    return [chart]


def _mark_name(chart: object) -> str:
    mark = chart.mark
    if isinstance(mark, str):
        return mark
    return str(getattr(mark, "type", mark))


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
    layers = _chart_layers(chart)
    line = next(layer for layer in layers if _mark_name(layer) == "line")
    points = next(layer for layer in layers if _mark_name(layer) == "circle")
    spec = line.to_dict()

    assert low > 15000
    assert high < 20000
    assert spec["encoding"]["detail"]["field"] == "segment"
    assert spec["encoding"]["y"]["scale"]["zero"] is False
    assert spec["encoding"]["y"]["scale"]["domain"][0] > 10000
    assert spec["encoding"]["x"]["scale"]["type"] == "utc"
    tooltip_fields = {item["field"] for item in spec["encoding"]["tooltip"]}
    assert {"time_label", "value", "unit"} <= tooltip_fields
    assert spec["encoding"]["x"]["title"] == "Time (Eastern Time)"
    assert points.data["time_label"].tolist()[0] == "2026-11-12 20:22:14 EST"
    assert points.data["time"].iloc[0] == pd.Timestamp("2026-11-13T01:22:14Z")
    assert points.data["value"].tolist() == [18500.0, 16075.0]
    assert net_numeric_change(
        pd.DataFrame({"observed_at": series["time"], "altitude_ft": series["value"]}),
        "altitude_ft",
    ) == pytest.approx(-2425.0)


def test_history_chart_shows_one_observation_as_a_point() -> None:
    series = time_series_frame(
        pd.DataFrame(
            {
                "observed_at": pd.to_datetime(["2026-11-01T12:00:00Z"], utc=True),
                "altitude_ft": [0.0],
            }
        ),
        "altitude_ft",
    )

    chart = history_chart(series, "Altitude (ft)")

    assert _mark_name(chart) == "circle"
    assert chart.data["value"].tolist() == [0.0]
    assert "line" not in {_mark_name(layer) for layer in _chart_layers(chart)}


def test_history_chart_does_not_connect_a_gap_longer_than_thirty_minutes() -> None:
    start = pd.Timestamp("2026-11-01T00:00:00Z")
    times: list[pd.Timestamp] = []
    values: list[float] = []
    for index in range(40):
        base = start + pd.Timedelta(hours=index)
        times.extend([base, base + pd.Timedelta(minutes=5)])
        values.extend([1000.0 + index, 1100.0 + index])
    times.append(start + pd.Timedelta(hours=50))
    values.append(0.0)
    series = time_series_frame(
        pd.DataFrame({"observed_at": times, "altitude_ft": values}),
        "altitude_ft",
    )
    chart = history_chart(series, "Altitude (ft)")
    layers = _chart_layers(chart)
    line = next(layer for layer in layers if _mark_name(layer) == "line")
    points = next(layer for layer in layers if _mark_name(layer) == "circle")

    assert series["segment"].nunique() == 41
    assert len(points.data) == 81
    assert 0.0 in set(points.data["value"])
    assert set(points.data["segment"]) == set(series["segment"])
    assert "Segment 41" not in set(line.data["segment"])
    for _segment, part in line.data.groupby("segment", sort=False):
        gaps = part.sort_values("time")["time"].diff().dt.total_seconds().dropna()
        assert (gaps <= TRACK_GAP_SECONDS).all()
        assert len(part) >= 2


def test_filter_history_dates_defaults_to_an_inclusive_range() -> None:
    history = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(
                [
                    "2026-11-01T00:00:00Z",
                    "2026-11-01T23:59:00Z",
                    "2026-11-03T00:00:00Z",
                ],
                utc=True,
            ),
            "altitude_ft": [0.0, None, 3000.0],
            "speed_knots": [100.0, 0.0, None],
        }
    )

    filtered = filter_history_dates(history, "2026-11-01", "2026-11-01", zone="UTC")
    stats = numeric_level_stats(filtered, "altitude_ft")

    assert len(filtered) == 2
    assert stats is not None
    assert stats["minimum"] == pytest.approx(0.0)
    assert stats["maximum"] == pytest.approx(0.0)
    assert stats["median"] == pytest.approx(0.0)
    assert numeric_level_stats(filtered, "speed_knots")["minimum"] == pytest.approx(0.0)
    assert len(filter_history_dates(history, "2026-11-01", "2026-11-03", zone="UTC")) == 3
    assert numeric_level_stats(filtered.iloc[0:0], "altitude_ft") is None


def test_measurement_table_distinguishes_zero_from_missing() -> None:
    history = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(
                ["2026-11-01T00:00:00Z", "2026-11-01T00:00:30Z"],
                utc=True,
            ),
            "latitude": [26.1, None],
            "longitude": [-80.1, -80.2],
            "altitude_ft": [0.0, None],
            "speed_knots": [0.0, 12.0],
            "vertical_rate_fpm": [0.0, None],
            "time_delta_seconds": [None, 30.0],
            "altitude_change_ft": [None, 0.0],
            "speed_change_knots": [None, 12.0],
            "calculated_vertical_rate_fpm": [None, 0.0],
        }
    )

    table = saved_change_table(history)

    assert table.loc[0, "Altitude (ft)"] == "0.0"
    assert table.loc[1, "Altitude (ft)"] == "unavailable"
    assert table.loc[0, "Ground speed (knots)"] == "0.0"
    assert table.loc[0, "Reported vertical rate (ft/min)"] == "0.0"
    assert table.loc[1, "Reported vertical rate (ft/min)"] == "unavailable"
    assert table.loc[1, "Altitude change (ft)"] == "0.0"
    assert table.loc[1, "Calculated vertical rate (ft/min)"] == "0.0"
    assert table.loc[0, "Calculated vertical rate (ft/min)"] == "no previous observation"
    assert table.loc[0, "Latitude"] == "26.10000"
    assert table.loc[1, "Latitude"] == "unavailable"


def test_history_map_uses_markers_and_marks_the_latest_position() -> None:
    history = pd.DataFrame(
        {
            "icao24": ["ab9d92", "ab9d92", "ab9d92"],
            "callsign": ["N848AA", "N848AA", "N848AA"],
            "observed_at": pd.to_datetime(
                [
                    "2026-11-01T00:00:00Z",
                    "2026-11-01T00:10:00Z",
                    "2026-11-01T02:00:00Z",
                ],
                utc=True,
            ),
            "latitude": [26.5, None, 26.8],
            "longitude": [-80.4, -80.5, -80.2],
            "altitude_ft": [1000.0, 1100.0, 0.0],
            "speed_knots": [100.0, 90.0, 80.0],
        }
    )

    markers = aircraft_history_markers(history)
    deck = aircraft_history_deck(markers)
    layer_types = [layer.type for layer in deck.layers]

    assert markers["role"].tolist() == ["Saved position", "Latest saved position"]
    assert markers["longitude"].tolist() == [-80.4, -80.2]
    assert markers["latitude"].tolist() == [26.5, 26.8]
    assert "PathLayer" not in layer_types
    assert layer_types == ["ScatterplotLayer", "ScatterplotLayer"]
    latest = deck.layers[-1]
    assert "[longitude, latitude]" in str(latest.get_position)
    assert "[latitude, longitude]" not in str(latest.get_position)
    latest_row = latest.data[0]
    assert latest_row["longitude"] == pytest.approx(-80.2)
    assert latest_row["latitude"] == pytest.approx(26.8)
    assert latest_row["role"] == "Latest saved position"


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
    assert "2026-11-12 19:22:52 EST" in message
    assert "2026-11-13 00:22:52 UTC" in status_message(LATEST, NOW, zone="UTC")
    assert "Data age: 2 hours." in message
    assert "dangerous" not in message.casefold()
    assert "crash" not in message.casefold()


def test_format_age_handles_missing_short_and_future_times() -> None:
    assert format_age(None, NOW) == "unknown"
    assert format_age(NOW, NOW) == "0 seconds"
    assert format_age(datetime(2026, 11, 13, 2, 17, 52, tzinfo=timezone.utc), NOW) == "5 minutes"
    assert format_age(datetime(2026, 11, 13, 3, 0, tzinfo=timezone.utc), NOW).startswith("ahead")


def test_dashboard_source_does_not_label_aircraft_as_dangerous() -> None:
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in ((ROOT / "dashboard" / "app.py"), (ROOT / "dashboard" / "anomaly_view.py"))
    ).casefold()

    for word in ("dangerous", "crash", "collision", "threat", "hazard"):
        assert word not in source
    assert "not a real-time aviation safety system" in source
    assert "not a probability of an emergency" in source


def test_readme_includes_powershell_dashboard_launch() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "```powershell" in readme
    assert "streamlit run dashboard/app.py" in readme
    assert "scripts/train_anomaly_models.py" in readme
    assert "docs/anomaly_evaluation.md" in readme
    assert "git clone https://github.com/roshiraji/SkySafe.git" in readme
    assert "data/processed/aircraft.parquet" in readme
    assert "Full-table inference" in (ROOT / "dashboard" / "anomaly_view.py").read_text(encoding="utf-8")
    assert "Held-out test window" in (ROOT / "dashboard" / "anomaly_view.py").read_text(encoding="utf-8")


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


def test_latest_snapshot_uses_collection_time_not_position_time() -> None:
    older_snapshot = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    newer_snapshot = datetime(2026, 12, 2, 12, 30, tzinfo=timezone.utc)
    frame = pd.DataFrame(
        [
            {
                "icao24": "oldac",
                "latitude": 26.6,
                "longitude": -80.2,
                "observed_at": older_snapshot,
                "position_at": newer_snapshot,
            },
            {
                "icao24": "newac",
                "latitude": 26.7,
                "longitude": -80.3,
                "observed_at": newer_snapshot,
                "position_at": older_snapshot,
            },
        ]
    )

    positions = latest_snapshot_positions(frame)
    filtered = filter_snapshot_dates(frame, newer_snapshot.date(), newer_snapshot.date())

    assert set(positions["icao24"]) == {"newac"}
    assert set(filtered["icao24"]) == {"newac"}


def test_eastern_display_follows_daylight_saving() -> None:
    summer = pd.Timestamp("2026-07-15T16:00:00Z")
    winter = pd.Timestamp("2026-01-15T16:00:00Z")

    assert format_timestamp(summer, "America/New_York") == "2026-07-15 12:00:00 EDT"
    assert format_timestamp(winter, "America/New_York") == "2026-01-15 11:00:00 EST"
    assert format_timestamp(summer, "UTC") == "2026-07-15 16:00:00 UTC"


def test_date_filters_use_eastern_calendar_days_and_keep_utc_instants() -> None:
    observed = pd.to_datetime(
        [
            "2026-03-08T04:30:00Z",
            "2026-03-08T05:00:00Z",
            "2026-03-09T03:30:00Z",
            "2026-03-09T04:00:00Z",
            "2026-11-01T03:30:00Z",
            "2026-11-01T04:00:00Z",
            "2026-11-01T05:30:00Z",
            "2026-11-01T06:30:00Z",
            "2026-11-02T04:59:00Z",
            "2026-11-02T05:00:00Z",
        ],
        utc=True,
    )
    history = pd.DataFrame({"observed_at": observed, "altitude_ft": range(len(observed))})
    stored = history["observed_at"].copy()

    spring = filter_history_dates(history, "2026-03-08", "2026-03-08", zone="America/New_York")
    fall = filter_history_dates(history, "2026-11-01", "2026-11-01", zone="America/New_York")
    utc_day = filter_snapshot_dates(
        history.assign(icao24="abc123"),
        "2026-11-01",
        "2026-11-01",
        zone="UTC",
    )

    assert list(spring["observed_at"]) == [
        pd.Timestamp("2026-03-08T05:00:00Z"),
        pd.Timestamp("2026-03-09T03:30:00Z"),
    ]
    assert list(fall["observed_at"]) == [
        pd.Timestamp("2026-11-01T04:00:00Z"),
        pd.Timestamp("2026-11-01T05:30:00Z"),
        pd.Timestamp("2026-11-01T06:30:00Z"),
        pd.Timestamp("2026-11-02T04:59:00Z"),
    ]
    assert pd.Timestamp("2026-11-01T03:30:00Z") in set(utc_day["observed_at"])
    assert pd.Timestamp("2026-11-02T04:59:00Z") not in set(utc_day["observed_at"])
    assert history["observed_at"].equals(stored)


def test_measurement_csv_includes_utc_and_eastern_columns() -> None:
    history = pd.DataFrame(
        {
            "observed_at": pd.to_datetime(["2026-11-13T00:02:00Z"], utc=True),
            "altitude_ft": [1000.0],
            "time_delta_seconds": [None],
            "altitude_change_ft": [None],
        }
    )

    table = saved_change_table(history)
    exported = table.to_csv(index=False)

    assert table.loc[0, "Observed at (UTC)"] == "2026-11-13 00:02:00 UTC"
    assert table.loc[0, "Observed at (Eastern Time)"] == "2026-11-12 19:02:00 EST"
    assert "Observed at (UTC)" in exported
    assert "Observed at (Eastern Time)" in exported
    assert history.loc[0, "observed_at"] == pd.Timestamp("2026-11-13T00:02:00Z")
    assert format_age(history.loc[0, "observed_at"], NOW) == "2 hours 20 minutes"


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
    assert "not a real-time aviation safety system" in visible
    assert "not a probability of an emergency" in visible
    assert "full-table inference" in visible
    assert "held-out test window" in visible
    assert "dangerous" not in visible
    assert "crash" not in visible
