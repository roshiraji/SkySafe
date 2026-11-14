"""Tests for cloud aircraft processing. Blob Storage and OpenSky are not called."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from azure.core.exceptions import ClientAuthenticationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "azure_functions"))

from dashboard.app import CHANGE_COLUMNS, LATEST_TABLE_COLUMNS  # noqa: E402
from process_job import ProcessingBudgetError, run_scheduled_processing  # noqa: E402
from processed_store import ProcessedDatasetStore, ProcessedStoreConfigError  # noqa: E402
from processing.aircraft_processor import process_observation_records  # noqa: E402

OLD_PARQUET = b"existing-parquet-bytes"


def _state(
    icao24: str | None,
    *,
    when: int,
    latitude: float = 26.7,
    longitude: float = -80.2,
    altitude_m: float | None = 1000.0,
    velocity: float | None = 100.0,
    callsign: str = "TST123",
) -> list:
    return [
        icao24,
        callsign,
        "United States",
        when,
        when,
        longitude,
        latitude,
        altitude_m,
        False,
        velocity,
        90.0,
        0.0,
        None,
        altitude_m,
        None,
        False,
        0,
    ]


def _payload(when: int, states: list) -> bytes:
    return json.dumps({"time": when, "states": states}).encode("utf-8")


class MemoryStore:
    """In-memory stand-in for the raw and processed containers."""

    def __init__(self, snapshots: dict[str, bytes | Exception] | None = None) -> None:
        self.account_name = "stskysafedev"
        self.processed_container = "processed-aircraft"
        self.snapshots = {} if snapshots is None else snapshots
        self.parquet = OLD_PARQUET
        self.locked = False
        self.held = False
        self.uploads = 0
        self.fail_upload = False

    def list_snapshot_names(self) -> list[str]:
        return sorted(self.snapshots)

    def download_snapshot(self, name: str) -> bytes:
        value = self.snapshots[name]
        if isinstance(value, Exception):
            raise value
        return value

    def acquire_lock(self):
        if self.locked:
            return None
        self.held = True
        return "lease-1"

    def renew_lock(self, lease) -> None:
        assert lease == "lease-1"

    def release_lock(self, lease) -> None:
        assert lease == "lease-1"
        self.held = False

    def upload_parquet(self, content: bytes) -> None:
        if self.fail_upload:
            raise RuntimeError("upload failed")
        self.uploads += 1
        self.parquet = content


def test_rebuild_uses_processor_and_writes_dashboard_columns() -> None:
    store = MemoryStore(
        {
            "states_20261114T013000000000Z.json": _payload(
                1_700_000_000,
                [_state("abc123", when=1_700_000_000, altitude_m=1000.0)],
            ),
            "states_20261114T013013000000Z.json": _payload(
                1_700_000_013,
                [_state("abc123", when=1_700_000_013, altitude_m=900.0, velocity=90.0)],
            ),
        }
    )

    result = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert result.status == "written"
    assert result.snapshots_read == 2
    assert result.output_rows == 2
    assert store.uploads == 1
    assert store.held is False
    frame = pd.read_parquet(io.BytesIO(store.parquet), engine="pyarrow")
    assert set(CHANGE_COLUMNS).issubset(frame.columns)
    assert set(LATEST_TABLE_COLUMNS).issubset(frame.columns)
    ordered = frame.sort_values("position_at")
    assert ordered["altitude_change_ft"].iloc[1] == pytest.approx(-100.0 * 3.28084)
    assert ordered["speed_change_knots"].iloc[1] == pytest.approx(-10.0 * 1.94384)
    assert ordered["calculated_vertical_rate_fpm"].iloc[1] == pytest.approx(
        -100.0 * 3.28084 / 13.0 * 60.0
    )
    assert pd.isna(ordered["calculated_vertical_rate_fpm"].iloc[0])


def test_duplicate_observations_keep_one_row_in_time_order() -> None:
    earlier = _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])
    later = _payload(1_700_000_100, [_state("abc123", when=1_700_000_100, altitude_m=1100.0)])
    store = MemoryStore(
        {
            "states_later.json": earlier,
            "states_earlier.json": later,
        }
    )

    result = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    frame = pd.read_parquet(io.BytesIO(store.parquet), engine="pyarrow")
    assert result.output_rows == 2
    assert frame["position_at"].is_monotonic_increasing
    assert frame["altitude_change_ft"].iloc[1] == pytest.approx(100.0 * 3.28084)

    duplicate = process_observation_records(
        [
            {
                "icao24": "abc123",
                "time_position": 10,
                "longitude": -80.2,
                "latitude": 26.7,
                "time": 10,
                "baro_altitude": 1000.0,
                "velocity": 50.0,
                "vertical_rate": 0.0,
            },
            {
                "icao24": "abc123",
                "time_position": 10,
                "longitude": -80.2,
                "latitude": 26.7,
                "time": 11,
                "baro_altitude": 1200.0,
                "velocity": 60.0,
                "vertical_rate": 0.0,
            },
        ]
    )
    assert len(duplicate) == 1


def test_empty_and_malformed_snapshots_do_not_stop_valid_rows() -> None:
    store = MemoryStore(
        {
            "states_empty.json": _payload(1_700_000_000, []),
            "states_bad.json": b"{not-json",
            "states_object.json": b"[]",
            "states_good.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
        }
    )

    result = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert result.status == "written"
    assert result.snapshots_read == 2
    assert result.snapshots_skipped == 2
    assert result.output_rows == 1


def test_missing_aircraft_fields_do_not_fail_the_job() -> None:
    store = MemoryStore(
        {
            "states_partial.json": _payload(
                1_700_000_000,
                [
                    ["abc123"],
                    [None, "NOID"],
                    "not-a-state",
                    _state("def456", when=1_700_000_000, altitude_m=None, velocity=None),
                ],
            )
        }
    )

    result = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    frame = pd.read_parquet(io.BytesIO(store.parquet), engine="pyarrow")
    assert result.output_rows == 2
    assert set(frame["icao24"]) == {"abc123", "def456"}
    missing = frame.loc[frame["icao24"] == "def456"].iloc[0]
    assert pd.isna(missing["altitude_ft"])
    assert pd.isna(missing["speed_knots"])


def test_empty_input_preserves_existing_parquet() -> None:
    store = MemoryStore({"states_empty.json": _payload(1_700_000_000, [])})

    result = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert result.status == "skipped_empty"
    assert store.parquet == OLD_PARQUET
    assert store.uploads == 0


def test_download_failure_preserves_existing_parquet() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": ClientAuthenticationError("denied"),
        }
    )

    with pytest.raises(ClientAuthenticationError):
        run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert store.parquet == OLD_PARQUET
    assert store.uploads == 0
    assert store.held is False


def test_upload_failure_preserves_existing_parquet() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    store.fail_upload = True

    with pytest.raises(RuntimeError, match="upload failed"):
        run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert store.parquet == OLD_PARQUET
    assert store.held is False


def test_budget_limit_preserves_existing_parquet() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": _payload(1_700_000_030, [_state("abc123", when=1_700_000_030)]),
        }
    )

    with pytest.raises(ProcessingBudgetError):
        run_scheduled_processing(store=store, max_snapshots=1, max_bytes=1_000_000)

    assert store.parquet == OLD_PARQUET
    assert store.uploads == 0


def test_second_run_does_not_overwrite_while_locked() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    store.locked = True

    result = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert result.status == "skipped_locked"
    assert store.parquet == OLD_PARQUET
    assert store.uploads == 0


def test_long_gap_keeps_altitude_change_and_withholds_vertical_rate() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": _payload(
                1_700_001_800,
                [_state("abc123", when=1_700_001_800, altitude_m=800.0)],
            ),
        }
    )

    run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    frame = pd.read_parquet(io.BytesIO(store.parquet), engine="pyarrow")
    ordered = frame.sort_values("position_at")
    assert ordered["altitude_change_ft"].iloc[1] == pytest.approx(-200.0 * 3.28084)
    assert pd.isna(ordered["calculated_vertical_rate_fpm"].iloc[1])
    assert ordered["time_delta_seconds"].iloc[1] == pytest.approx(1800.0)


def test_changes_do_not_cross_aircraft() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(
                1_700_000_000,
                [
                    _state("aaa111", when=1_700_000_000, altitude_m=100.0),
                    _state("bbb222", when=1_700_000_010, altitude_m=5000.0),
                ],
            )
        }
    )

    run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    frame = pd.read_parquet(io.BytesIO(store.parquet), engine="pyarrow")
    assert frame["altitude_change_ft"].isna().all()


def test_missing_storage_account_raises_before_a_client_is_required(monkeypatch) -> None:
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME", raising=False)

    with pytest.raises(ProcessedStoreConfigError):
        ProcessedDatasetStore.from_env()


def test_timer_function_calls_the_processing_job(monkeypatch) -> None:
    import function_app
    import process_job

    calls: list[bool] = []
    monkeypatch.setattr(process_job, "run_scheduled_processing", lambda: calls.append(True))

    class Timer:
        past_due = False

    function_app.process_aircraft_snapshots(Timer())

    assert calls == [True]


def test_staged_package_imports_processor_without_repository_src(tmp_path: Path) -> None:
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "azure_functions" / "stage_package.ps1"),
        ],
        check=True,
        cwd=ROOT,
    )
    vendor_src = ROOT / "azure_functions" / "vendor" / "src"
    assert (vendor_src / "processing" / "aircraft_processor.py").is_file()
    assert (vendor_src / "ingestion" / "opensky_client.py").is_file()

    script = (
        "import processing.aircraft_processor as processor\n"
        "import ingestion.opensky_client as client\n"
        "assert processor.transform_aircraft_frame is not None\n"
        "assert client.state_vectors_to_records is not None\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(vendor_src)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
