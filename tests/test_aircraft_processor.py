"""Tests for trajectory changes. They use local frames and do not call OpenSky."""

from __future__ import annotations

import pandas as pd
import pytest

from processing.aircraft_processor import calculate_trajectory_changes


def _track(icao24: str, times: list[str], altitudes: list[float], speeds: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "icao24": icao24,
            "position_at": pd.to_datetime(times, utc=True),
            "altitude_ft": altitudes,
            "speed_knots": speeds,
        }
    )


def test_altitude_change_is_numeric_and_long_gaps_skip_vertical_rate() -> None:
    frame = _track(
        "adea26",
        [
            "2026-11-13T01:22:14Z",
            "2026-11-13T01:22:27Z",
            "2026-11-13T01:23:47Z",
        ],
        [18500.0, 18200.0, 16500.0],
        [382.6, 382.3, 358.5],
    )

    result = calculate_trajectory_changes(frame)

    assert pd.isna(result.loc[0, "altitude_change_ft"])
    assert result.loc[1, "altitude_change_ft"] == pytest.approx(-300.0)
    assert result.loc[2, "altitude_change_ft"] == pytest.approx(-1700.0)
    assert result.loc[1, "time_delta_seconds"] == pytest.approx(13.0)
    assert result.loc[1, "calculated_vertical_rate_fpm"] == pytest.approx(-300.0 / 13.0 * 60.0)
    assert pd.isna(result.loc[2, "calculated_vertical_rate_fpm"])
    assert result["altitude_ft"].dtype.kind == "f"


def test_changes_do_not_cross_from_one_aircraft_to_another() -> None:
    frame = pd.concat(
        [
            _track("aaa111", ["2026-11-13T00:00:00Z"], [1000.0], [120.0]),
            _track("bbb222", ["2026-11-13T00:00:10Z"], [5000.0], [200.0]),
        ],
        ignore_index=True,
    )

    result = calculate_trajectory_changes(frame)

    assert result["altitude_change_ft"].isna().all()
    assert result["speed_change_knots"].isna().all()
    assert result["calculated_vertical_rate_fpm"].isna().all()


def test_missing_altitude_stays_missing() -> None:
    frame = _track(
        "a8303f",
        ["2026-11-13T01:22:12Z", "2026-11-13T01:22:28Z"],
        [float("nan"), float("nan")],
        [100.0, 110.0],
    )

    result = calculate_trajectory_changes(frame)

    assert result["time_delta_seconds"].iloc[1] == pytest.approx(16.0)
    assert result["altitude_change_ft"].isna().all()
    assert result["speed_change_knots"].iloc[1] == pytest.approx(10.0)
