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
    """In-memory stand-in for the raw and processed containers.

    The legacy ``aircraft.parquet`` bytes stay in ``legacy_parquet``. Incremental
    runs write version blobs and ``current.json`` instead.
    """

    def __init__(self, snapshots: dict[str, bytes | Exception] | None = None) -> None:
        self.account_name = "stskysafedev"
        self.processed_container = "processed-aircraft"
        self.snapshots = {} if snapshots is None else dict(snapshots)
        self.snapshot_etags = {name: f"etag:{name}" for name in self.snapshots}
        self.legacy_parquet = OLD_PARQUET
        self.blobs: dict[str, bytes] = {}
        self.blob_etags: dict[str, str] = {}
        self.locked = False
        self.held = False
        self.uploads = 0
        self.commits = 0
        self.bootstrap_commits = 0
        self.downloads: list[str] = []
        self.fail_upload = False
        self.fail_pointer = False
        self.fail_bootstrap = False
        self.fail_bootstrap_delete = False
        self.inject_existing_pointer = False
        self._etag_serial = 0

    def list_snapshot_names(self) -> list[str]:
        return [entry.name for entry in self.list_snapshot_entries()]

    def list_snapshot_entries(self):
        from processed_store import RawSnapshot

        entries = []
        for name in sorted(self.snapshots):
            value = self.snapshots[name]
            size = len(value) if isinstance(value, (bytes, bytearray)) else 0
            entries.append(RawSnapshot(name, self.snapshot_etags.get(name, f"etag:{name}"), size))
        return entries

    def download_snapshot(self, name: str) -> bytes:
        self.downloads.append(name)
        value = self.snapshots[name]
        if isinstance(value, Exception):
            raise value
        return value

    def processed_exists(self, name: str) -> bool:
        return name in self.blobs

    def download_processed(self, name: str) -> tuple[bytes, str]:
        if name not in self.blobs:
            raise FileNotFoundError(name)
        return self.blobs[name], self.blob_etags[name]

    def upload_processed(self, name: str, content: bytes, content_type: str) -> None:
        del content_type
        if self.fail_upload:
            raise RuntimeError("upload failed")
        self.uploads += 1
        self._etag_serial += 1
        self.blobs[name] = content
        self.blob_etags[name] = f"blob-etag-{self._etag_serial}"

    def commit_pointer(self, content: bytes, expected_etag: str | None) -> None:
        if self.inject_existing_pointer:
            self.blobs["current.json"] = b'{"schema": 1, "version_id": "kept", "parquet_blob": "versions/kept/aircraft.parquet", "manifest_blob": "versions/kept/manifest.json"}\n'
            self.blob_etags["current.json"] = "injected"
            self.inject_existing_pointer = False
        self._commit_named(
            "current.json",
            content,
            expected_etag,
            self.fail_pointer,
            "pointer failed",
            "current.json",
        )
        self.commits += 1

    def commit_bootstrap(self, content: bytes, expected_etag: str | None) -> None:
        self._commit_named(
            "bootstrap.json",
            content,
            expected_etag,
            self.fail_bootstrap,
            "bootstrap checkpoint failed",
            "bootstrap.json",
        )
        self.bootstrap_commits += 1

    def _commit_named(self, name, content, expected_etag, fail, fail_message, label) -> None:
        if fail:
            raise RuntimeError(fail_message)
        current = self.blob_etags.get(name)
        if expected_etag is None:
            if current is not None:
                from processed_store import PointerConflict

                raise PointerConflict(f"{label} already exists.")
        elif current != expected_etag:
            from processed_store import PointerConflict

            raise PointerConflict(f"{label} was updated by another run.")
        self.uploads += 1
        self._etag_serial += 1
        self.blobs[name] = content
        self.blob_etags[name] = f"blob-etag-{self._etag_serial}"

    def delete_bootstrap_artifacts(self) -> None:
        if self.fail_bootstrap_delete:
            raise RuntimeError("bootstrap cleanup failed")
        for name in [name for name in self.blobs if name == "bootstrap.json" or name.startswith("bootstrap/")]:
            del self.blobs[name]
            self.blob_etags.pop(name, None)

    def list_version_ids(self) -> list[str]:
        found = set()
        for name in self.blobs:
            parts = name.split("/")
            if len(parts) >= 2 and parts[0] == "versions" and parts[1]:
                found.add(parts[1])
        return sorted(found)

    def delete_version(self, version_id: str) -> None:
        prefix = f"versions/{version_id}/"
        for name in [name for name in self.blobs if name.startswith(prefix)]:
            del self.blobs[name]
            self.blob_etags.pop(name, None)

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

    @property
    def parquet(self) -> bytes:
        pointer = self.blobs.get("current.json")
        if pointer is None:
            return self.legacy_parquet
        payload = json.loads(pointer)
        return self.blobs[payload["parquet_blob"]]

    @property
    def bootstrap_parquet(self) -> bytes:
        payload = json.loads(self.blobs["bootstrap.json"])
        return self.blobs[payload["parquet_blob"]]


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
    assert store.commits == 1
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

    assert result.status == "bootstrap"
    assert result.snapshots_read == 2
    assert result.snapshots_skipped == 2
    assert result.output_rows == 1
    assert store.commits == 0
    assert "current.json" not in store.blobs
    frame = pd.read_parquet(io.BytesIO(store.bootstrap_parquet), engine="pyarrow")
    assert set(frame["icao24"]) == {"abc123"}
    assert store.legacy_parquet == OLD_PARQUET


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


def test_empty_snapshot_is_recorded_without_touching_legacy_parquet() -> None:
    store = MemoryStore({"states_empty.json": _payload(1_700_000_000, [])})

    result = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert result.status == "written"
    assert result.output_rows == 0
    assert result.snapshots_read == 1
    assert store.legacy_parquet == OLD_PARQUET
    assert store.commits == 1
    manifest = json.loads(store.blobs[json.loads(store.blobs["current.json"])["manifest_blob"]])
    assert manifest["snapshots"] == [
        {"empty": True, "etag": "etag:states_empty.json", "name": "states_empty.json", "observations": 0}
    ]

    second = run_scheduled_processing(store=store, max_snapshots=10, max_bytes=1_000_000)

    assert second.status == "unchanged"
    assert second.snapshots_read == 0
    assert store.commits == 1
    assert store.downloads == ["states_empty.json"]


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


def test_snapshot_budget_publishes_a_prefix() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": _payload(1_700_000_030, [_state("abc123", when=1_700_000_030)]),
        }
    )

    result = run_scheduled_processing(store=store, max_snapshots=1, max_bytes=1_000_000)

    assert result.status == "bootstrap"
    assert result.snapshots_read == 1
    assert result.snapshots_pending == 1
    assert result.output_rows == 1
    assert store.commits == 0
    assert "current.json" not in store.blobs
    assert store.legacy_parquet == OLD_PARQUET
    frame = pd.read_parquet(io.BytesIO(store.bootstrap_parquet), engine="pyarrow")
    assert list(frame["source_snapshot"]) == ["states_a.json"]

    finished = run_scheduled_processing(store=store, max_snapshots=1, max_bytes=1_000_000)

    assert finished.status == "written"
    assert finished.output_rows == 2
    assert finished.snapshots_read == 1
    assert store.downloads == ["states_a.json", "states_b.json"]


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
    assert (vendor_src / "processing" / "incremental.py").is_file()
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
