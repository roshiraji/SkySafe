"""Rule-screen tests. All rows are synthetic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from analysis.anomaly_detector import DATA_QUALITY, UNUSUAL_MEASUREMENT, RuleConfig, detect_anomalies

START = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def test_every_rule_respects_the_threshold_boundary() -> None:
    rows = [
        _row("highvr", vertical=6000.0),
        _row("highvr2", vertical=6000.1),
        _row("lowvr", vertical=-6000.0),
        _row("lowvr2", vertical=-6000.1),
        _row("fast", speed=700.0),
        _row("fast2", speed=700.1),
        _row("highalt", altitude=50000.0),
        _row("highalt2", altitude=50000.1),
        _row("groundalt", on_ground=True, altitude=5000.0, speed=10),
        _row("groundalt2", on_ground=True, altitude=5000.1, speed=10),
        _row("groundspeed", on_ground=True, altitude=100, speed=100.0),
        _row("groundspeed2", on_ground=True, altitude=100, speed=100.1),
        _row("stale", age=300.0),
        _row("stale2", age=300.1),
        _row("badspeed", speed=-0.1),
        _row("zerospeed", speed=0.0),
        _row("sea", altitude=-300.0),
        _row("missingground", on_ground=True, altitude=None, speed=5),
    ]
    flags = detect_anomalies(pd.DataFrame(rows)).flags
    fired = set(zip(flags["icao24"], flags["rule_id"], strict=True))

    assert ("highvr", "vertical_rate_above_6000_fpm") not in fired
    assert ("highvr2", "vertical_rate_above_6000_fpm") in fired
    assert ("lowvr", "vertical_rate_below_minus_6000_fpm") not in fired
    assert ("lowvr2", "vertical_rate_below_minus_6000_fpm") in fired
    assert ("fast", "ground_speed_above_700_knots") not in fired
    assert ("fast2", "ground_speed_above_700_knots") in fired
    assert ("highalt", "airborne_altitude_above_50000_ft") not in fired
    assert ("highalt2", "airborne_altitude_above_50000_ft") in fired
    assert ("groundalt", "on_ground_altitude_above_5000_ft") not in fired
    assert ("groundalt2", "on_ground_altitude_above_5000_ft") in fired
    assert ("groundspeed", "on_ground_speed_above_100_knots") not in fired
    assert ("groundspeed2", "on_ground_speed_above_100_knots") in fired
    assert ("stale", "position_age_above_300_seconds") not in fired
    assert ("stale2", "position_age_above_300_seconds") in fired
    assert ("badspeed", "negative_ground_speed") in fired
    assert ("zerospeed", "negative_ground_speed") not in fired
    assert ("sea", "airborne_altitude_above_50000_ft") not in fired
    assert "altitude" not in " ".join(flags.loc[flags["icao24"].eq("sea"), "rule_id"])
    assert "missingground" not in set(flags["icao24"])


def test_invalid_coordinates_and_bounding_box_are_separate() -> None:
    frame = pd.DataFrame(
        [
            _row("missing", latitude=None, longitude=None),
            _row("impossible", latitude=91.0, longitude=-80.2),
            _row("origin", latitude=0.0, longitude=0.0),
            _row("outside", latitude=27.5, longitude=-80.2),
            _row("inside", latitude=26.6, longitude=-80.2),
        ]
    )
    result = detect_anomalies(frame)
    fired = set(zip(result.flags["icao24"], result.flags["rule_id"], strict=True))

    assert ("impossible", "invalid_coordinates") in fired
    assert ("origin", "invalid_coordinates") in fired
    assert ("outside", "outside_bounding_box") in fired
    assert ("outside", "invalid_coordinates") not in fired
    assert ("inside", "outside_bounding_box") not in fired
    assert ("missing", "invalid_coordinates") not in fired
    missing_coordinates = result.missing.loc[result.missing["measurement"].eq("coordinates"), "icao24"]
    assert "missing" in set(missing_coordinates)


def test_inconsistent_and_invalid_timestamps() -> None:
    broken = _row("future")
    broken["position_at"] = START + timedelta(seconds=30)
    broken["position_age_seconds"] = -30
    unreadable = _row("badclock")
    unreadable["time"] = "not-a-time"
    unreadable["observed_at"] = None
    result = detect_anomalies(pd.DataFrame([broken, unreadable, _row("ok")]))
    fired = set(zip(result.flags["icao24"], result.flags["rule_id"], strict=True))

    assert ("future", "inconsistent_timestamp") in fired
    assert ("badclock", "invalid_timestamp") in fired
    assert ("ok", "invalid_timestamp") not in fired
    assert ("ok", "inconsistent_timestamp") not in fired


def test_multiple_flags_and_stable_duplicate_ids() -> None:
    first = _row("multi", on_ground=True, altitude=113600, speed=220, vertical=6720)
    second = _row("multi", on_ground=True, altitude=113600, speed=220, vertical=6720)
    result = detect_anomalies(pd.DataFrame([first, second]))
    multi = result.flags.loc[result.flags["icao24"].eq("multi")]

    assert set(multi["rule_id"]) >= {
        "vertical_rate_above_6000_fpm",
        "on_ground_altitude_above_5000_ft",
        "on_ground_speed_above_100_knots",
        "duplicate_icao24_timestamp",
    }
    assert set(multi["category"]) == {UNUSUAL_MEASUREMENT, DATA_QUALITY}
    ids = result.observations["observation_id"].tolist()
    assert ids[0] != ids[1]
    assert ids[0].endswith("#1")
    assert ids[1].endswith("#2")
    again = detect_anomalies(pd.DataFrame([first, second])).observations["observation_id"].tolist()
    assert again == ids


def test_observation_id_matches_for_integer_and_whole_float_timestamps() -> None:
    row = _row("same")
    as_float = pd.DataFrame([row])
    as_int = as_float.copy()
    as_int["time_position"] = as_int["time_position"].round().astype("int64")

    float_id = detect_anomalies(as_float).observations["observation_id"].iloc[0]
    int_id = detect_anomalies(as_int).observations["observation_id"].iloc[0]

    assert float_id == int_id
    assert ".0|" not in float_id


def test_rule_explanation_includes_the_observed_value_and_units() -> None:
    from analysis.inference import build_analysis_frame

    frame = pd.DataFrame([_row("fast", vertical=6500)])
    result = build_analysis_frame(frame, Path("missing-models"))
    text = result["table"]["rule_explanation"].iloc[0]

    assert "feet per minute" in text
    assert "6,500.0" in text
    assert "6,000.0" in text


def test_rules_use_processed_units_and_ignore_long_gaps() -> None:
    high_meters_but_normal_feet = _row("meters", altitude=15000)
    high_meters_but_normal_feet["baro_altitude"] = 50001
    later = _row("gap", altitude=40000, when=START + timedelta(minutes=30), vertical=100)
    earlier = _row("gap", altitude=1000, when=START, vertical=100)
    result = detect_anomalies(pd.DataFrame([high_meters_but_normal_feet, earlier, later]))

    assert "meters" not in set(result.flags["icao24"])
    assert "gap" not in set(result.flags["icao24"])
    flagged = detect_anomalies(pd.DataFrame([_row("feet", altitude=51000)])).flags
    assert "airborne_altitude_above_50000_ft" in set(flagged["rule_id"])


def test_missing_on_ground_altitude_is_tracked_and_not_flagged() -> None:
    result = detect_anomalies(pd.DataFrame([_row("parked", on_ground=True, altitude=None, speed=8)]))
    assert result.flags.empty
    missing = result.missing
    altitude = missing.loc[missing["measurement"].eq("altitude_ft")].iloc[0]
    assert altitude["context"] == "on_ground"
    assert altitude["icao24"] == "parked"


def test_thresholds_are_configurable() -> None:
    config = RuleConfig(ground_speed_knots=400, lamin=0, lomin=0, lamax=1, lomax=1)
    flags = detect_anomalies(pd.DataFrame([_row("custom", speed=450)]), config).flags
    assert "ground_speed_above_700_knots" in set(flags["rule_id"])
    assert flags.iloc[0]["threshold"] == 400


def _row(
    icao: str,
    *,
    when: datetime = START,
    altitude: float | None = 10000,
    speed: float | None = 180,
    vertical: float | None = 0,
    latitude: float | None = 26.6,
    longitude: float | None = -80.2,
    age: float = 1,
    on_ground: bool = False,
) -> dict[str, object]:
    return {
        "icao24": icao,
        "callsign": icao.upper(),
        "observed_at": when,
        "position_at": when - timedelta(seconds=age),
        "time": when.timestamp(),
        "time_position": (when - timedelta(seconds=age)).timestamp(),
        "latitude": latitude,
        "longitude": longitude,
        "altitude_ft": altitude,
        "speed_knots": speed,
        "vertical_rate_fpm": vertical,
        "position_age_seconds": age,
        "on_ground": on_ground,
    }
