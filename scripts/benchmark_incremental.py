"""Compare a full in-memory rebuild with incremental processing.

This uses generated snapshots and the in-memory store from the tests. It does
not call OpenSky or Azure. The previously reported 1,514-snapshot archive is
not downloaded here.

From the project root:

    .\\.venv\\Scripts\\python.exe scripts\\benchmark_incremental.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "azure_functions"))
sys.path.insert(0, str(ROOT / "tests"))

from process_job import run_scheduled_processing  # noqa: E402
from test_azure_process import MemoryStore, _payload, _state  # noqa: E402


def _snapshots(count: int) -> dict[str, bytes]:
    snapshots = {}
    for index in range(count):
        when = 1_700_000_000 + index * 20
        name = f"states_{index:04d}.json"
        altitude = 1000.0 + (index % 5) * 10.0
        snapshots[name] = _payload(
            when,
            [_state(f"abc{index % 4:03d}", when=when, altitude_m=altitude, latitude=26.5 + (index % 7) * 0.01)],
        )
    return snapshots


def _run(store: MemoryStore) -> tuple[object, float]:
    started = time.perf_counter()
    result = run_scheduled_processing(store=store, max_snapshots=10_000, max_bytes=64 * 1024 * 1024)
    elapsed = time.perf_counter() - started
    return result, elapsed


def main() -> None:
    base = _snapshots(40)
    extra_name = "states_0040.json"
    extra = _payload(1_700_000_000 + 40 * 20, [_state("abc000", when=1_700_000_000 + 40 * 20, altitude_m=1400.0)])

    full_store = MemoryStore({**base, extra_name: extra})
    full_result, full_seconds = _run(full_store)

    incremental = MemoryStore(dict(base))
    bootstrap, bootstrap_seconds = _run(incremental)
    after_bootstrap = len(incremental.downloads)
    idle, idle_seconds = _run(incremental)
    idle_downloads = len(incremental.downloads) - after_bootstrap
    incremental.snapshots[extra_name] = extra
    incremental.snapshot_etags[extra_name] = f"etag:{extra_name}"
    update, update_seconds = _run(incremental)

    report = {
        "fixture_snapshots": 40,
        "full_rebuild_of_41": {
            "files_downloaded": len(full_store.downloads),
            "raw_bytes": full_result.raw_bytes,
            "seconds": round(full_seconds, 4),
            "observations": full_result.output_rows,
        },
        "incremental_bootstrap_of_40": {
            "files_downloaded": bootstrap.snapshots_read,
            "raw_bytes": bootstrap.raw_bytes,
            "seconds": round(bootstrap_seconds, 4),
            "observations": bootstrap.output_rows,
        },
        "incremental_no_new_data": {
            "files_downloaded": idle_downloads,
            "raw_bytes": idle.raw_bytes,
            "seconds": round(idle_seconds, 4),
            "observations": idle.output_rows,
            "status": idle.status,
        },
        "incremental_one_new_snapshot": {
            "files_downloaded": update.snapshots_read,
            "raw_bytes": update.raw_bytes,
            "seconds": round(update_seconds, 4),
            "observations": update.output_rows,
        },
        "same_observation_count": full_result.output_rows == update.output_rows,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
