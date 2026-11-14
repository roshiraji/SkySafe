"""Rebuild the processed aircraft table from raw JSON already in Blob Storage.

This job does not call the OpenSky API. It reads saved snapshots, uses the
same transformations as the local processor, and uploads one Parquet file.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

from processed_store import ProcessedDatasetStore
from processing.aircraft_processor import (
    dataframe_to_parquet_bytes,
    process_observation_records,
    records_from_snapshot,
)

logger = logging.getLogger("skysafe.processing")

# A 30-minute schedule stores about 48 snapshots per day. Two thousand files,
# at a few tens of kilobytes each, stay within a 512 MB instance and a
# 10-minute function timeout. A larger container is refused instead of
# writing a partial history.
DEFAULT_MAX_SNAPSHOTS = 2000
DEFAULT_MAX_BYTES = 64 * 1024 * 1024


class ProcessingBudgetError(RuntimeError):
    """Raised when a full rebuild would be too large to finish safely."""


@dataclass(frozen=True)
class ProcessResult:
    """What one processing run did with the existing Parquet blob."""

    status: str
    snapshots_listed: int
    snapshots_read: int
    snapshots_skipped: int
    output_rows: int


def run_scheduled_processing(
    *,
    store: ProcessedDatasetStore | None = None,
    log: logging.Logger | None = None,
    max_snapshots: int | None = None,
    max_bytes: int | None = None,
) -> ProcessResult:
    """Read every saved snapshot and replace Parquet only after a full success."""
    active_log = log or logger
    snapshot_limit = DEFAULT_MAX_SNAPSHOTS if max_snapshots is None else max_snapshots
    byte_limit = DEFAULT_MAX_BYTES if max_bytes is None else max_bytes
    if store is None:
        snapshot_limit = _int_env("PROCESSING_MAX_SNAPSHOTS", snapshot_limit)
        byte_limit = _int_env("PROCESSING_MAX_BYTES", byte_limit)
        store = ProcessedDatasetStore.from_env()

    lease = store.acquire_lock()
    if lease is None:
        active_log.warning(
            "Aircraft processing is already running. aircraft.parquet was left unchanged."
        )
        return ProcessResult("skipped_locked", 0, 0, 0, 0)

    try:
        return _rebuild(store, active_log, snapshot_limit, byte_limit, lease)
    finally:
        try:
            store.release_lock(lease)
        except Exception as exc:
            active_log.error(
                "Could not release the processing lock (%s).",
                type(exc).__name__,
            )


def _rebuild(
    store: ProcessedDatasetStore,
    active_log: logging.Logger,
    snapshot_limit: int,
    byte_limit: int,
    lease: object,
) -> ProcessResult:
    names = [name for name in store.list_snapshot_names() if _is_snapshot_name(name)]
    names.sort()
    if len(names) > snapshot_limit:
        active_log.error(
            "Found %s snapshots, above the limit of %s. aircraft.parquet was left unchanged.",
            len(names),
            snapshot_limit,
        )
        raise ProcessingBudgetError(
            f"Refusing to rebuild from {len(names)} snapshots because the limit is {snapshot_limit}."
        )

    records: list[dict] = []
    read_count = 0
    skipped = 0
    total_bytes = 0
    for index, name in enumerate(names, start=1):
        try:
            raw = store.download_snapshot(name)
        except Exception as exc:
            active_log.error(
                "Could not read snapshot %s (%s). aircraft.parquet was left unchanged.",
                name,
                type(exc).__name__,
            )
            raise
        total_bytes += len(raw)
        if total_bytes > byte_limit:
            active_log.error(
                "Raw snapshots exceed %s bytes. aircraft.parquet was left unchanged.",
                byte_limit,
            )
            raise ProcessingBudgetError(
                f"Refusing to rebuild because the snapshots exceed {byte_limit} bytes."
            )
        if index % 10 == 0:
            store.renew_lock(lease)
        try:
            payload = json.loads(raw)
            records.extend(records_from_snapshot(payload))
        except (json.JSONDecodeError, UnicodeError, ValueError, TypeError) as exc:
            skipped += 1
            active_log.warning(
                "Skipped malformed snapshot %s (%s).",
                name,
                type(exc).__name__,
            )
            continue
        read_count += 1

    store.renew_lock(lease)
    frame = process_observation_records(records)
    if frame.empty:
        active_log.warning(
            "Read %s snapshots and skipped %s malformed snapshots. "
            "No valid observations were found. aircraft.parquet was left unchanged.",
            read_count,
            skipped,
        )
        return ProcessResult("skipped_empty", len(names), read_count, skipped, 0)

    payload_bytes = dataframe_to_parquet_bytes(frame)
    store.upload_parquet(payload_bytes)
    active_log.info(
        "Read %s raw snapshots, skipped %s malformed snapshots, "
        "and wrote %s observations to %s/%s.",
        read_count,
        skipped,
        len(frame),
        store.account_name,
        store.processed_container,
    )
    return ProcessResult("written", len(names), read_count, skipped, len(frame))


def _is_snapshot_name(name: str) -> bool:
    filename = name.rsplit("/", 1)[-1]
    return filename.startswith("states_") and filename.endswith(".json")


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ProcessingBudgetError(f"{name} must be an integer.") from exc
    if value < 1:
        raise ProcessingBudgetError(f"{name} must be at least 1.")
    return value
