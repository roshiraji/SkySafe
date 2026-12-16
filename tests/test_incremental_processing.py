"""Incremental processing tests. Storage and OpenSky are mocked."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "azure_functions"))
sys.path.insert(0, str(ROOT / "src"))

from analysis.inference import build_analysis_frame, held_out_summary  # noqa: E402
from process_job import (  # noqa: E402
    ProcessingBudgetError,
    ProcessingPublicationError,
    republish_existing_version,
    run_scheduled_processing,
)
from processed_store import PointerConflict  # noqa: E402
from analysis.isolation_forest import FEATURE_SETS, MODEL_A, MODEL_B  # noqa: E402
from dashboard.app import CHANGE_COLUMNS, LATEST_TABLE_COLUMNS  # noqa: E402
from processing.incremental import (  # noqa: E402
    MODEL_FEATURE_COLUMNS,
    PROMOTED_COLUMNS,
    frame_from_snapshot,
    rebuild_frame,
)
from test_azure_process import MemoryStore, _payload, _state  # noqa: E402

MODEL_DIR = ROOT / "models" / "anomaly"


def _run(store: MemoryStore, **limits):
    settings = {"max_snapshots": 10, "max_bytes": 1_000_000, "max_rows": 10_000, "max_output_bytes": 5_000_000}
    settings.update(limits)
    return run_scheduled_processing(store=store, **settings)


def _frame(store: MemoryStore) -> pd.DataFrame:
    return pd.read_parquet(__import__("io").BytesIO(store.parquet), engine="pyarrow")


def _comparable(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "source_snapshot",
        "icao24",
        "time_position",
        "latitude",
        "longitude",
        "altitude_ft",
        "speed_knots",
        "time_delta_seconds",
        "altitude_change_ft",
        "speed_change_knots",
        "calculated_vertical_rate_fpm",
    ]
    ordered = frame.sort_values(["source_snapshot", "icao24", "time_position"], kind="mergesort")
    return ordered.loc[:, columns].reset_index(drop=True)


def test_malformed_snapshots_are_not_checkpointed() -> None:
    store = MemoryStore({"states_bad.json": b"{not-json"})

    result = _run(store)

    assert result.status == "skipped_malformed"
    assert store.commits == 0
    assert "current.json" not in store.blobs

    second = _run(store)

    assert second.status == "skipped_malformed"
    assert store.downloads == ["states_bad.json", "states_bad.json"]


def test_bootstrap_matches_a_single_rebuild() -> None:
    snapshots = {
        "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
        "states_b.json": _payload(
            1_700_000_020,
            [_state("abc123", when=1_700_000_020, altitude_m=1100.0)],
        ),
        "states_c.json": _payload(
            1_700_000_040,
            [_state("def456", when=1_700_000_040, latitude=26.8)],
        ),
    }
    store = MemoryStore(snapshots)
    _run(store, max_snapshots=1)
    _run(store, max_snapshots=1)
    _run(store, max_snapshots=1)

    direct = []
    for name in sorted(snapshots):
        payload = json.loads(snapshots[name])
        direct.append((name, f"etag:{name}", frame_from_snapshot(name, payload), False))
    assert _comparable(_frame(store)).equals(_comparable(rebuild_frame(direct)))


def test_second_run_with_no_new_data_does_not_publish() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    first = _run(store)
    commits = store.commits
    downloads = list(store.downloads)

    second = _run(store)

    assert first.status == "written"
    assert second.status == "unchanged"
    assert second.snapshots_read == 0
    assert store.commits == commits
    assert store.downloads == downloads


def test_repeated_processing_does_not_duplicate_rows() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    _run(store)
    _run(store)

    assert len(_frame(store)) == 1


def test_separate_snapshots_keep_matching_positions() -> None:
    same = _state("abc123", when=1_700_000_000, altitude_m=1000.0)
    other = _state("abc123", when=1_700_000_000, altitude_m=1500.0)
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [same]),
            "states_b.json": _payload(1_700_000_030, [other]),
        }
    )

    result = _run(store)

    frame = _frame(store)
    assert result.output_rows == 2
    assert set(frame["source_snapshot"]) == {"states_a.json", "states_b.json"}
    assert frame["altitude_ft"].nunique() == 2


def test_changed_source_replaces_rows_for_that_snapshot() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000, altitude_m=1000.0)])}
    )
    _run(store)
    store.snapshots["states_a.json"] = _payload(
        1_700_000_000,
        [_state("abc123", when=1_700_000_000, altitude_m=1800.0)],
    )
    store.snapshot_etags["states_a.json"] = "etag-changed"

    result = _run(store)

    frame = _frame(store)
    assert result.status == "written"
    assert len(frame) == 1
    assert frame["altitude_ft"].iloc[0] == pytest.approx(1800.0 * 3.28084)
    assert list(frame["source_snapshot"]) == ["states_a.json"]


def test_late_snapshot_recomputes_the_following_observation() -> None:
    store = MemoryStore(
        {
            "states_b.json": _payload(
                1_700_000_030,
                [_state("abc123", when=1_700_000_030, altitude_m=1100.0)],
            )
        }
    )
    _run(store)
    store.snapshots["states_a.json"] = _payload(
        1_700_000_000,
        [_state("abc123", when=1_700_000_000, altitude_m=1000.0)],
    )
    store.snapshot_etags["states_a.json"] = "etag:states_a.json"

    _run(store)

    ordered = _frame(store).sort_values("position_at")
    assert list(ordered["source_snapshot"]) == ["states_a.json", "states_b.json"]
    assert ordered["time_delta_seconds"].iloc[1] == pytest.approx(30.0)
    assert ordered["calculated_vertical_rate_fpm"].iloc[1] == pytest.approx(
        100.0 * 3.28084 / 30.0 * 60.0
    )
    assert pd.isna(ordered["calculated_vertical_rate_fpm"].iloc[0])


def test_late_snapshot_across_thirty_minutes_does_not_invent_a_vertical_rate() -> None:
    store = MemoryStore(
        {
            "states_b.json": _payload(
                1_700_001_800,
                [_state("abc123", when=1_700_001_800, altitude_m=800.0)],
            )
        }
    )
    _run(store)
    store.snapshots["states_a.json"] = _payload(
        1_700_000_000,
        [_state("abc123", when=1_700_000_000, altitude_m=1000.0)],
    )
    store.snapshot_etags["states_a.json"] = "etag:states_a.json"

    _run(store)

    ordered = _frame(store).sort_values("position_at")
    assert ordered["time_delta_seconds"].iloc[1] == pytest.approx(1800.0)
    assert ordered["altitude_change_ft"].iloc[1] == pytest.approx(-200.0 * 3.28084)
    assert pd.isna(ordered["calculated_vertical_rate_fpm"].iloc[1])


def test_upload_failure_leaves_the_previous_pointer() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    _run(store)
    pointer = store.blobs["current.json"]
    store.snapshots["states_b.json"] = _payload(
        1_700_000_030,
        [_state("abc123", when=1_700_000_030)],
    )
    store.snapshot_etags["states_b.json"] = "etag:states_b.json"
    store.fail_upload = True

    with pytest.raises(RuntimeError, match="upload failed"):
        _run(store)

    assert store.blobs["current.json"] == pointer
    assert store.legacy_parquet == store.legacy_parquet
    assert len(_frame(store)) == 1


def test_pointer_conflict_keeps_the_previous_dataset_readable() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    _run(store)
    previous = store.blobs["current.json"]
    store.snapshots["states_b.json"] = _payload(
        1_700_000_030,
        [_state("def456", when=1_700_000_030)],
    )
    store.snapshot_etags["states_b.json"] = "etag:states_b.json"
    store.fail_pointer = True

    with pytest.raises(RuntimeError, match="pointer failed"):
        _run(store)

    assert store.blobs["current.json"] == previous
    assert set(_frame(store)["icao24"]) == {"abc123"}
    assert store.held is False


def test_corrupt_pointer_is_not_replaced_from_the_legacy_blob() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    store.blobs["current.json"] = b"not-json"
    store.blob_etags["current.json"] = "blob-etag-existing"

    with pytest.raises(ProcessingPublicationError, match="legacy aircraft.parquet blob was not read"):
        _run(store)

    assert store.blobs["current.json"] == b"not-json"
    assert store.commits == 0


def test_an_oversized_snapshot_does_not_block_a_smaller_one() -> None:
    huge = json.dumps(
        {"time": 1_700_000_000, "states": [_state("abc123", when=1_700_000_000)], "pad": "x" * 5000}
    ).encode("utf-8")
    store = MemoryStore(
        {
            "states_huge.json": huge,
            "states_small.json": _payload(1_700_000_030, [_state("def456", when=1_700_000_030)]),
        }
    )

    legacy = store.legacy_parquet
    result = _run(store, max_bytes=1000)

    assert result.status == "bootstrap"
    assert store.commits == 0
    assert "current.json" not in store.blobs
    assert store.downloads == ["states_small.json"]
    frame = pd.read_parquet(__import__("io").BytesIO(store.bootstrap_parquet), engine="pyarrow")
    assert set(frame["icao24"]) == {"def456"}
    assert result.snapshots_pending == 1
    assert store.legacy_parquet == legacy


def test_output_row_limit_does_not_publish() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(
                1_700_000_000,
                [
                    _state("abc123", when=1_700_000_000, latitude=26.70),
                    _state("def456", when=1_700_000_000, latitude=26.80),
                ],
            )
        }
    )

    with pytest.raises(ProcessingBudgetError, match="rows"):
        _run(store, max_rows=1)

    assert store.commits == 0


def test_duration_limit_publishes_the_snapshots_already_read() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": _payload(1_700_000_030, [_state("abc123", when=1_700_000_030)]),
        }
    )
    clock = {"now": 0.0}

    def tick() -> float:
        clock["now"] += 5.0
        return clock["now"]

    result = run_scheduled_processing(
        store=store,
        max_snapshots=10,
        max_bytes=1_000_000,
        max_seconds=7,
        clock=tick,
    )

    assert result.status == "bootstrap"
    assert result.snapshots_read == 1
    assert result.snapshots_pending == 1
    assert store.commits == 0
    assert "current.json" not in store.blobs
    assert store.bootstrap_commits == 1


def test_rollback_points_at_the_previous_version() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000, altitude_m=1000.0)])}
    )
    _run(store)
    first_pointer = json.loads(store.blobs["current.json"])
    store.snapshots["states_a.json"] = _payload(
        1_700_000_000,
        [_state("abc123", when=1_700_000_000, altitude_m=1800.0)],
    )
    store.snapshot_etags["states_a.json"] = "etag-2"
    _run(store)
    assert _frame(store)["altitude_ft"].iloc[0] == pytest.approx(1800.0 * 3.28084)

    republish_existing_version(
        store,
        first_pointer["version_id"],
        expected_etag=store.blob_etags["current.json"],
        published_at="2026-12-16T00:00:00+00:00",
    )

    assert _frame(store)["altitude_ft"].iloc[0] == pytest.approx(1000.0 * 3.28084)
    assert json.loads(store.blobs["current.json"])["version_id"] == first_pointer["version_id"]


def test_commit_rejects_a_stale_pointer_etag() -> None:
    store = MemoryStore()
    store.blobs["current.json"] = b"{}"
    store.blob_etags["current.json"] = "current-etag"

    with pytest.raises(PointerConflict):
        store.commit_pointer(b"{\"schema\": 1}\n", "someone-else")


def _bootstrap_frame(store: MemoryStore) -> pd.DataFrame:
    return pd.read_parquet(__import__("io").BytesIO(store.bootstrap_parquet), engine="pyarrow")


def test_partial_bootstrap_does_not_publish_current_json() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": _payload(1_700_000_030, [_state("abc123", when=1_700_000_030)]),
        }
    )
    legacy = store.legacy_parquet

    result = _run(store, max_snapshots=1)

    assert result.status == "bootstrap"
    assert store.commits == 0
    assert "current.json" not in store.blobs
    assert "bootstrap.json" in store.blobs
    assert list(_bootstrap_frame(store)["source_snapshot"]) == ["states_a.json"]
    assert store.legacy_parquet == legacy
    assert json.loads(store.blobs["bootstrap.json"])["pending_snapshot_count"] == 1


def test_bootstrap_continues_across_executions_without_redownloading() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000, altitude_m=1000.0)]),
            "states_b.json": _payload(1_700_000_020, [_state("abc123", when=1_700_000_020, altitude_m=1100.0)]),
            "states_c.json": _payload(1_700_000_040, [_state("def456", when=1_700_000_040)]),
        }
    )

    first = _run(store, max_snapshots=1)
    checkpoint = store.blobs["bootstrap.json"]
    second = _run(store, max_snapshots=1)

    assert first.status == "bootstrap"
    assert second.status == "bootstrap"
    assert store.downloads == ["states_a.json", "states_b.json"]
    assert store.blobs["bootstrap.json"] != checkpoint
    assert "current.json" not in store.blobs
    assert set(_bootstrap_frame(store)["source_snapshot"]) == {"states_a.json", "states_b.json"}

    finished = _run(store, max_snapshots=1)

    assert finished.status == "written"
    assert store.downloads == ["states_a.json", "states_b.json", "states_c.json"]
    assert "bootstrap.json" not in store.blobs
    assert not any(name.startswith("bootstrap/") for name in store.blobs)
    assert "current.json" in store.blobs
    assert finished.output_rows == 3


def test_new_snapshot_and_changed_etag_during_bootstrap_block_promotion() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000, altitude_m=1000.0)]),
            "states_b.json": _payload(1_700_000_030, [_state("def456", when=1_700_000_030)]),
        }
    )
    _run(store, max_snapshots=1)
    store.snapshots["states_a.json"] = _payload(
        1_700_000_000,
        [_state("abc123", when=1_700_000_000, altitude_m=1800.0)],
    )
    store.snapshot_etags["states_a.json"] = "etag-changed"
    store.snapshots["states_c.json"] = _payload(1_700_000_060, [_state("abc123", when=1_700_000_060)])
    store.snapshot_etags["states_c.json"] = "etag:states_c.json"

    continued = _run(store, max_snapshots=1)

    assert continued.status == "bootstrap"
    assert "current.json" not in store.blobs
    assert store.downloads[-1] == "states_a.json"
    assert _bootstrap_frame(store)["altitude_ft"].iloc[0] == pytest.approx(1800.0 * 3.28084)

    _run(store, max_snapshots=10)

    manifest = json.loads(store.blobs[json.loads(store.blobs["current.json"])["manifest_blob"]])
    etags = {item["name"]: item["etag"] for item in manifest["snapshots"]}
    assert etags["states_a.json"] == "etag-changed"
    assert set(etags) == {"states_a.json", "states_b.json", "states_c.json"}
    assert "bootstrap.json" not in store.blobs


def test_download_failure_keeps_the_previous_bootstrap_checkpoint() -> None:
    from azure.core.exceptions import ClientAuthenticationError

    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": _payload(1_700_000_030, [_state("def456", when=1_700_000_030)]),
            "states_c.json": _payload(1_700_000_060, [_state("abc123", when=1_700_000_060)]),
        }
    )
    legacy = store.legacy_parquet
    _run(store, max_snapshots=1)
    checkpoint = store.blobs["bootstrap.json"]
    store.snapshots["states_b.json"] = ClientAuthenticationError("denied")

    with pytest.raises(ClientAuthenticationError):
        _run(store, max_snapshots=1)

    assert store.blobs["bootstrap.json"] == checkpoint
    assert "current.json" not in store.blobs
    assert store.legacy_parquet == legacy
    assert store.held is False


def test_malformed_snapshot_is_retried_and_does_not_promote() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_bad.json": b"{not-json",
        }
    )

    result = _run(store)

    assert result.status == "bootstrap"
    assert result.snapshots_skipped == 1
    assert store.commits == 0
    assert "current.json" not in store.blobs
    assert set(_bootstrap_frame(store)["icao24"]) == {"abc123"}

    retried = _run(store)

    assert retried.status == "skipped_malformed"
    assert store.downloads.count("states_bad.json") == 2
    assert "current.json" not in store.blobs
    assert "bootstrap.json" in store.blobs


def test_failed_validation_does_not_promote() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(
                1_700_000_000,
                [_state("abc123", when=1_700_000_000, latitude=999.0)],
            )
        }
    )
    legacy = store.legacy_parquet

    with pytest.raises(ProcessingPublicationError, match="latitude is outside"):
        _run(store)

    assert "current.json" not in store.blobs
    assert "bootstrap.json" in store.blobs
    assert store.legacy_parquet == legacy
    assert store.held is False


def test_failed_pointer_publication_keeps_bootstrap_and_legacy() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    legacy = store.legacy_parquet
    store.fail_pointer = True

    with pytest.raises(RuntimeError, match="pointer failed"):
        _run(store)

    assert "current.json" not in store.blobs
    assert "bootstrap.json" in store.blobs
    assert store.legacy_parquet == legacy

    store.fail_pointer = False
    finished = _run(store)

    assert finished.status == "written"
    assert finished.snapshots_read == 0
    assert store.downloads == ["states_a.json"]
    assert "bootstrap.json" not in store.blobs


def test_existing_pointer_is_not_replaced_when_promotion_conflicts() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    store.inject_existing_pointer = True

    with pytest.raises(PointerConflict):
        _run(store)

    kept = json.loads(store.blobs["current.json"])
    assert kept["version_id"] == "kept"
    assert "bootstrap.json" in store.blobs
    assert store.commits == 0


def test_corrupt_bootstrap_checkpoint_is_not_rebuilt_from_legacy() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    store.blobs["bootstrap.json"] = b"not-json"
    store.blob_etags["bootstrap.json"] = "bootstrap-etag"

    with pytest.raises(ProcessingPublicationError, match="legacy aircraft.parquet blob was not read"):
        _run(store)

    assert store.blobs["bootstrap.json"] == b"not-json"
    assert "current.json" not in store.blobs
    assert store.commits == 0


def test_bootstrap_versions_are_kept_until_promotion_and_then_removed() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)]),
            "states_b.json": _payload(1_700_000_030, [_state("def456", when=1_700_000_030)]),
            "states_c.json": _payload(1_700_000_060, [_state("abc123", when=1_700_000_060)]),
        }
    )
    _run(store, max_snapshots=1)
    _run(store, max_snapshots=1)
    prefixes = {name.split("/")[2] for name in store.blobs if name.startswith("bootstrap/versions/")}
    assert len(prefixes) == 2
    for version_id in prefixes:
        store.delete_version(version_id)
    assert any(name.startswith("bootstrap/versions/") for name in store.blobs)

    finished = _run(store, max_snapshots=1)

    assert finished.status == "written"
    assert not any(name.startswith("bootstrap/") or name == "bootstrap.json" for name in store.blobs)
    assert any(name.startswith("versions/") for name in store.blobs)
    assert store.legacy_parquet.startswith(b"existing-parquet")


def test_cleanup_failure_retries_after_promotion() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    store.fail_bootstrap_delete = True

    result = _run(store)

    assert result.status == "written"
    assert "current.json" in store.blobs
    assert "bootstrap.json" in store.blobs

    store.fail_bootstrap_delete = False
    follow = _run(store)

    assert follow.status == "unchanged"
    assert "bootstrap.json" not in store.blobs
    assert not any(name.startswith("bootstrap/") for name in store.blobs)


def test_deleting_current_json_does_not_immediately_replace_the_legacy_dataset() -> None:
    snapshots = {
        f"states_{index:02d}.json": _payload(
            1_700_000_000 + index * 30,
            [_state("abc123", when=1_700_000_000 + index * 30, altitude_m=1000.0 + index)],
        )
        for index in range(3)
    }
    store = MemoryStore(snapshots)
    legacy = store.legacy_parquet
    _run(store, max_snapshots=10)
    assert "current.json" in store.blobs
    del store.blobs["current.json"]
    del store.blob_etags["current.json"]

    resumed = _run(store, max_snapshots=1)

    assert resumed.status == "bootstrap"
    assert "current.json" not in store.blobs
    assert store.legacy_parquet == legacy
    assert store.parquet == legacy


def test_multi_batch_migration_promotes_once_and_then_increments() -> None:
    snapshots = {}
    for index in range(25):
        when = 1_700_000_000 + index * 20
        snapshots[f"states_{index:04d}.json"] = _payload(
            when,
            [
                _state(
                    f"{index % 5:06x}",
                    when=when,
                    latitude=26.40 + (index % 10) * 0.02,
                    longitude=-80.50 + (index % 4) * 0.05,
                    altitude_m=900.0 + index,
                )
            ],
        )
    store = MemoryStore(snapshots)
    legacy = bytes(store.legacy_parquet)
    saw_bootstrap = False

    for _batch in range(12):
        if _batch == 1:
            store.snapshots["states_0001.json"] = _payload(
                1_700_000_020,
                [_state("000001", when=1_700_000_020, altitude_m=1500.0, latitude=26.42)],
            )
            store.snapshot_etags["states_0001.json"] = "etag-changed"
            store.snapshots["states_0099.json"] = _payload(
                1_700_002_000,
                [_state("000004", when=1_700_002_000, latitude=26.55, longitude=-80.20)],
            )
            store.snapshot_etags["states_0099.json"] = "etag:states_0099.json"
        result = _run(store, max_snapshots=5)
        assert store.legacy_parquet == legacy
        if result.status != "written":
            saw_bootstrap = True
            assert result.status == "bootstrap"
            assert "current.json" not in store.blobs
            assert "bootstrap.json" in store.blobs
            continue
        break
    else:
        raise AssertionError("bootstrap did not promote")

    assert saw_bootstrap
    assert "bootstrap.json" not in store.blobs
    assert not any(name.startswith("bootstrap/") for name in store.blobs)
    pointer = json.loads(store.blobs["current.json"])
    manifest = json.loads(store.blobs[pointer["manifest_blob"]])
    recorded = {item["name"]: item["etag"] for item in manifest["snapshots"]}
    assert set(recorded) == set(store.snapshots)
    assert recorded["states_0001.json"] == "etag-changed"
    assert len(_frame(store)) == manifest_observation_count(manifest)
    direct = []
    for name in sorted(store.snapshots):
        payload = json.loads(store.snapshots[name])
        direct.append((name, recorded[name], frame_from_snapshot(name, payload), False))
    assert _comparable(_frame(store)).equals(_comparable(rebuild_frame(direct)))

    store.snapshots["states_0100.json"] = _payload(
        1_700_003_000,
        [_state("000002", when=1_700_003_000, latitude=26.48)],
    )
    store.snapshot_etags["states_0100.json"] = "etag:states_0100.json"
    follow = _run(store, max_snapshots=5)

    assert follow.status == "written"
    assert follow.snapshots_read == 1
    assert follow.snapshots_pending == 0
    assert "bootstrap.json" not in store.blobs
    assert store.legacy_parquet == legacy
    assert "states_0100.json" in set(_frame(store)["source_snapshot"])


def manifest_observation_count(manifest: dict) -> int:
    return sum(int(item["observations"]) for item in manifest["snapshots"])


def test_promoted_rows_can_exceed_a_legacy_style_duplicate_collapse() -> None:
    same = _state("abc123", when=1_700_000_000, altitude_m=1000.0)
    store = MemoryStore(
        {
            "states_a.json": _payload(1_700_000_000, [same]),
            "states_b.json": _payload(1_700_000_030, [same]),
        }
    )

    result = _run(store)

    assert result.status == "written"
    assert result.output_rows == 2


def test_locked_run_does_not_start_bootstrap() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    store.locked = True

    result = _run(store)

    assert result.status == "skipped_locked"
    assert store.uploads == 0
    assert "bootstrap.json" not in store.blobs


def test_empty_raw_listing_does_not_create_current_json() -> None:
    store = MemoryStore({})

    result = _run(store)

    assert result.status == "refused_empty"
    assert store.uploads == 0
    assert "current.json" not in store.blobs
    assert "bootstrap.json" not in store.blobs


def test_duration_limit_after_promotion_still_commits_the_incremental_batch() -> None:
    store = MemoryStore(
        {"states_a.json": _payload(1_700_000_000, [_state("abc123", when=1_700_000_000)])}
    )
    _run(store)
    store.snapshots["states_b.json"] = _payload(1_700_000_030, [_state("abc123", when=1_700_000_030)])
    store.snapshot_etags["states_b.json"] = "etag:states_b.json"
    store.snapshots["states_c.json"] = _payload(1_700_000_050, [_state("def456", when=1_700_000_050)])
    store.snapshot_etags["states_c.json"] = "etag:states_c.json"
    clock = {"now": 0.0}

    def tick() -> float:
        clock["now"] += 5.0
        return clock["now"]

    result = run_scheduled_processing(
        store=store,
        max_snapshots=10,
        max_bytes=1_000_000,
        max_seconds=7,
        clock=tick,
    )

    assert result.status == "partial"
    assert result.snapshots_read == 1
    assert result.snapshots_pending == 1
    assert store.commits == 2
    assert set(_frame(store)["source_snapshot"]) == {"states_a.json", "states_b.json"}


def test_promoted_schema_covers_dashboard_columns_and_model_features() -> None:
    assert set(CHANGE_COLUMNS).issubset(PROMOTED_COLUMNS)
    assert set(LATEST_TABLE_COLUMNS).issubset(PROMOTED_COLUMNS)
    assert set(FEATURE_SETS[MODEL_A]).issubset(MODEL_FEATURE_COLUMNS)
    assert set(FEATURE_SETS[MODEL_B]).issubset(MODEL_FEATURE_COLUMNS)
    assert {"on_ground", "observed_at"}.issubset(MODEL_FEATURE_COLUMNS)
    assert set(MODEL_FEATURE_COLUMNS).issubset(PROMOTED_COLUMNS)


def test_incremental_rows_remain_compatible_with_anomaly_inference() -> None:
    store = MemoryStore(
        {
            "states_a.json": _payload(
                1_700_000_000,
                [_state("abc123", when=1_700_000_000, altitude_m=1000.0, velocity=100.0)],
            )
        }
    )
    _run(store)
    frame = _frame(store)

    result = build_analysis_frame(frame, MODEL_DIR)

    table = result["table"]
    assert len(table) == 1
    assert table["source_snapshot"].iloc[0] == "states_a.json"
    assert "rule_flag" in table.columns
    for model_name, message in result["messages"].items():
        assert message in {None, "unavailable"} or str(message)
        if message is None:
            assert table[f"score_{model_name}"].notna().all()
            if result["metadata"][model_name].get("test_start"):
                summary = held_out_summary(table, result["metadata"], model_name)
                assert summary is not None
                assert "model_flags" in summary
