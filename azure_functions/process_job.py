"""Incrementally publish the processed aircraft table from raw JSON in Blob Storage.

This job does not call the OpenSky API. It reads saved snapshots, uses the
same transformations as the local processor, and commits a new dataset version
only after that version has been uploaded and checked. The legacy
``aircraft.parquet`` blob is not replaced.

While ``current.json`` is absent, progress is stored in ``bootstrap.json``.
That checkpoint is not the dataset the dashboard or the training loader reads.
``current.json`` is created only after the listed raw archive is fully
reconciled and the completed table passes validation.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
from processed_store import PointerConflict, ProcessedDatasetStore, RawSnapshot
from processing.aircraft_processor import dataframe_to_parquet_bytes
from processing.incremental import (
    BOOTSTRAP_BLOB,
    POINTER_BLOB,
    Manifest,
    apply_updates,
    bootstrap_document,
    bootstrap_from_document,
    bootstrap_manifest_blob,
    bootstrap_parquet_blob,
    dumps_document,
    empty_manifest,
    frame_from_snapshot,
    manifest_document,
    manifest_from_document,
    pending_names,
    pointer_document,
    pointer_from_document,
    validate_promoted_dataset,
    version_manifest_blob,
    version_parquet_blob,
)

logger = logging.getLogger("skysafe.processing")

# Per run, not for the whole raw archive. Two hundred small snapshots stay
# inside a 512 MB instance. A larger backlog continues on the next hour.
DEFAULT_MAX_SNAPSHOTS = 200
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_ROWS = 250_000
DEFAULT_MAX_SECONDS = 480
PARQUET_TYPE = "application/vnd.apache.parquet"
JSON_TYPE = "application/json"


class ProcessingBudgetError(RuntimeError):
    """Raised when this run cannot publish without crossing a resource limit."""


class ProcessingPublicationError(RuntimeError):
    """Raised when a version cannot be checked or the pointer cannot move."""


@dataclass(frozen=True)
class ProcessResult:
    """What one processing run did with the committed dataset."""

    status: str
    snapshots_listed: int
    snapshots_read: int
    snapshots_skipped: int
    output_rows: int
    snapshots_pending: int = 0
    raw_bytes: int = 0


def run_scheduled_processing(
    *,
    store: ProcessedDatasetStore | None = None,
    log: logging.Logger | None = None,
    max_snapshots: int | None = None,
    max_bytes: int | None = None,
    max_output_bytes: int | None = None,
    max_rows: int | None = None,
    max_seconds: float | None = None,
    clock=None,
    version_id_factory=None,
) -> ProcessResult:
    """Apply new or changed snapshots and commit a version when anything changed."""

    active_log = log or logger
    limits = _limits(
        store is None,
        max_snapshots,
        max_bytes,
        max_output_bytes,
        max_rows,
        max_seconds,
    )
    if store is None:
        store = ProcessedDatasetStore.from_env()
    now = time.monotonic if clock is None else clock
    new_version_id = _version_id if version_id_factory is None else version_id_factory

    lease = store.acquire_lock()
    if lease is None:
        active_log.warning(
            "Aircraft processing is already running. The committed dataset was left unchanged."
        )
        return ProcessResult("skipped_locked", 0, 0, 0, 0)

    try:
        return _incremental(store, active_log, limits, now, new_version_id, lease)
    finally:
        try:
            store.release_lock(lease)
        except Exception as exc:
            active_log.error(
                "Could not release the processing lock (%s).",
                type(exc).__name__,
            )


def republish_existing_version(
    store: ProcessedDatasetStore,
    version_id: str,
    *,
    expected_etag: str | None,
    published_at: str | None = None,
) -> None:
    """Point ``current.json`` at a version that is already stored.

    The caller must hold the processing lease. Both version files are read
    before the pointer moves. This does not rebuild rows and does not write
    the legacy Parquet blob.
    """

    parquet_blob = version_parquet_blob(version_id)
    manifest_blob = version_manifest_blob(version_id)
    parquet_bytes, _parquet_etag = store.download_processed(parquet_blob)
    manifest_bytes, _manifest_etag = store.download_processed(manifest_blob)
    frame = pd.read_parquet(_bytes_buffer(parquet_bytes), engine="pyarrow")
    manifest = manifest_from_document(json.loads(manifest_bytes))
    _check_version(frame, manifest, len(frame))
    stamp = published_at or _timestamp()
    document = pointer_document(
        version_id=version_id,
        parquet_blob=parquet_blob,
        manifest_blob=manifest_blob,
        previous_version_id=None,
        observation_count=len(frame),
        snapshot_count=len(manifest.names()),
        published_at=stamp,
    )
    store.commit_pointer(dumps_document(document), expected_etag)


def _incremental(store, active_log, limits, clock, new_version_id, lease) -> ProcessResult:
    started = clock()
    if store.processed_exists(POINTER_BLOB):
        _discard_bootstrap_artifacts(store, active_log)
        return _publish_committed(store, active_log, limits, clock, new_version_id, lease, started)
    return _bootstrap(store, active_log, limits, clock, new_version_id, lease, started)


def _publish_committed(store, active_log, limits, clock, new_version_id, lease, started) -> ProcessResult:
    entries = _listed_snapshots(store)
    frame, manifest, pointer_etag, previous_version = _load_committed(store)
    pending = pending_names([(entry.name, entry.etag) for entry in entries], manifest)
    if not pending:
        active_log.info(
            "No new or changed snapshots. The committed dataset was left unchanged (%s observations).",
            len(frame),
        )
        return ProcessResult("unchanged", len(entries), 0, 0, len(frame), 0, 0)

    selected, _deferred, rejected = _select_batch(entries, pending, limits)
    for name, _etag in rejected:
        active_log.error(
            "Snapshot %s is larger than the per-run byte limit of %s. It was not downloaded.",
            name,
            limits["max_bytes"],
        )
    if not selected:
        active_log.error(
            "No pending snapshot fits this run. %s remain. The committed dataset was left unchanged.",
            len(pending),
        )
        raise ProcessingBudgetError(
            "Refusing to publish because no pending snapshot fits the per-run limits."
        )

    updates, read_count, skipped_names, raw_bytes, stopped_early = _download_selected(
        store,
        active_log,
        selected,
        limits,
        clock,
        started,
        lease,
    )
    store.renew_lock(lease)
    skipped = len(skipped_names)
    if not updates and skipped:
        active_log.warning(
            "Skipped %s malformed snapshots and had no snapshot to apply. "
            "The committed dataset was left unchanged.",
            skipped,
        )
        return ProcessResult(
            "skipped_malformed",
            len(entries),
            read_count,
            skipped,
            len(frame),
            len(pending),
            raw_bytes,
        )

    updated_frame, updated_manifest = apply_updates(frame, manifest, updates)
    if len(updated_frame) > limits["max_rows"]:
        active_log.error(
            "Processed table would have %s rows, above the limit of %s. "
            "The committed dataset was left unchanged.",
            len(updated_frame),
            limits["max_rows"],
        )
        raise ProcessingBudgetError(
            f"Refusing to publish {len(updated_frame)} rows because the limit is {limits['max_rows']}."
        )

    version_id = new_version_id()
    parquet_bytes = dataframe_to_parquet_bytes(updated_frame)
    if len(parquet_bytes) > limits["max_output_bytes"]:
        active_log.error(
            "Processed Parquet would be %s bytes, above the limit of %s. "
            "The committed dataset was left unchanged.",
            len(parquet_bytes),
            limits["max_output_bytes"],
        )
        raise ProcessingBudgetError(
            f"Refusing to publish a Parquet file of {len(parquet_bytes)} bytes."
        )
    manifest_payload = manifest_document(updated_manifest, version_id)
    manifest_bytes = dumps_document(manifest_payload)
    _check_version(updated_frame, updated_manifest, len(updated_frame))

    parquet_blob = version_parquet_blob(version_id)
    manifest_blob = version_manifest_blob(version_id)
    store.upload_processed(parquet_blob, parquet_bytes, PARQUET_TYPE)
    store.upload_processed(manifest_blob, manifest_bytes, JSON_TYPE)
    _read_back(store, parquet_blob, manifest_blob, parquet_bytes, manifest_bytes, len(updated_frame))

    document = pointer_document(
        version_id=version_id,
        parquet_blob=parquet_blob,
        manifest_blob=manifest_blob,
        previous_version_id=previous_version,
        observation_count=len(updated_frame),
        snapshot_count=len(updated_manifest.names()),
        published_at=_timestamp(),
    )
    try:
        store.commit_pointer(dumps_document(document), pointer_etag)
    except PointerConflict:
        active_log.error(
            "current.json changed while this run was publishing %s. The previous pointer was left in place.",
            version_id,
        )
        raise
    _retain_versions(store, active_log, version_id, previous_version)

    applied = {name for name, _etag, _frame, _empty in updates}
    remaining = [
        name for name, _etag in pending if name not in applied and name not in skipped_names
    ]
    status = "partial" if remaining or stopped_early else "written"
    active_log.info(
        "Read %s snapshots, skipped %s malformed snapshots, wrote %s observations, "
        "and committed %s. %s snapshots remain pending.",
        read_count,
        skipped,
        len(updated_frame),
        version_id,
        len(remaining),
    )
    return ProcessResult(
        status,
        len(entries),
        read_count,
        skipped,
        len(updated_frame),
        len(remaining),
        raw_bytes,
    )


def _bootstrap(store, active_log, limits, clock, new_version_id, lease, started) -> ProcessResult:
    """Continue the private checkpoint. Create current.json only when the archive is complete."""

    entries = _listed_snapshots(store)
    if not entries:
        active_log.error(
            "The raw archive listing is empty. current.json was not created and aircraft.parquet was not read."
        )
        return ProcessResult("refused_empty", 0, 0, 0, 0)

    frame, manifest, checkpoint_etag, previous_version = _load_bootstrap(store)
    pending = pending_names([(entry.name, entry.etag) for entry in entries], manifest)
    if not pending:
        return _promote_bootstrap(
            store,
            active_log,
            new_version_id,
            frame,
            manifest,
            entries,
        )

    batch = _apply_pending(
        store,
        active_log,
        limits,
        clock,
        started,
        lease,
        frame,
        manifest,
        entries,
        pending,
    )
    if isinstance(batch, ProcessResult):
        return batch

    updated_frame, updated_manifest, _updates, read_count, skipped_names, raw_bytes, stopped_early = batch
    version_id = new_version_id()
    parquet_bytes = dataframe_to_parquet_bytes(updated_frame)
    if len(parquet_bytes) > limits["max_output_bytes"]:
        active_log.error(
            "Processed Parquet would be %s bytes, above the limit of %s. "
            "The bootstrap checkpoint and current.json were left unchanged.",
            len(parquet_bytes),
            limits["max_output_bytes"],
        )
        raise ProcessingBudgetError(
            f"Refusing to publish a Parquet file of {len(parquet_bytes)} bytes."
        )
    manifest_payload = manifest_document(updated_manifest, version_id)
    manifest_bytes = dumps_document(manifest_payload)
    _check_version(updated_frame, updated_manifest, len(updated_frame))
    parquet_blob = bootstrap_parquet_blob(version_id)
    manifest_blob = bootstrap_manifest_blob(version_id)
    _store_version(store, parquet_blob, manifest_blob, parquet_bytes, manifest_bytes, len(updated_frame))

    fresh = _listed_snapshots(store)
    fresh_pairs = [(entry.name, entry.etag) for entry in fresh]
    fresh_pending = pending_names(fresh_pairs, updated_manifest)
    document = bootstrap_document(
        version_id=version_id,
        parquet_blob=parquet_blob,
        manifest_blob=manifest_blob,
        previous_version_id=previous_version,
        observation_count=len(updated_frame),
        snapshot_count=len(updated_manifest.names()),
        updated_at=_timestamp(),
        pending_snapshot_count=len(fresh_pending),
    )
    try:
        store.commit_bootstrap(dumps_document(document), checkpoint_etag)
    except PointerConflict:
        active_log.error(
            "bootstrap.json changed while this run was checkpointing %s. current.json was not created.",
            version_id,
        )
        raise

    if fresh_pending or stopped_early:
        active_log.info(
            "Bootstrap checkpoint %s saved %s observations from %s snapshots. "
            "current.json was not created. %s snapshots remain pending.",
            version_id,
            len(updated_frame),
            len(updated_manifest.names()),
            len(fresh_pending),
        )
        return ProcessResult(
            "bootstrap",
            len(fresh),
            read_count,
            len(skipped_names),
            len(updated_frame),
            len(fresh_pending),
            raw_bytes,
        )

    return _promote_bootstrap(
        store,
        active_log,
        new_version_id,
        updated_frame,
        updated_manifest,
        fresh,
        snapshots_read=read_count,
        snapshots_skipped=len(skipped_names),
        raw_bytes=raw_bytes,
    )


def _promote_bootstrap(
    store,
    active_log,
    new_version_id,
    frame,
    manifest,
    entries,
    *,
    snapshots_read: int = 0,
    snapshots_skipped: int = 0,
    raw_bytes: int = 0,
) -> ProcessResult:
    """Copy a completed bootstrap table to versions/ and then create current.json."""

    pairs = [(entry.name, entry.etag) for entry in entries]
    try:
        check = validate_promoted_dataset(frame, manifest, pairs)
    except (ValueError, TypeError) as exc:
        active_log.error("Bootstrap validation failed (%s). current.json was not created.", exc)
        raise ProcessingPublicationError(str(exc)) from exc

    version_id = new_version_id()
    parquet_bytes = dataframe_to_parquet_bytes(frame)
    manifest_bytes = dumps_document(manifest_document(manifest, version_id))
    parquet_blob = version_parquet_blob(version_id)
    manifest_blob = version_manifest_blob(version_id)
    _store_version(store, parquet_blob, manifest_blob, parquet_bytes, manifest_bytes, len(frame))
    stored_frame, stored_manifest = _loaded_version(store, parquet_blob, manifest_blob)
    try:
        validate_promoted_dataset(stored_frame, stored_manifest, pairs)
    except (ValueError, TypeError) as exc:
        active_log.error(
            "The stored version failed validation (%s). current.json was not created.",
            exc,
        )
        raise ProcessingPublicationError(str(exc)) from exc

    if store.processed_exists(POINTER_BLOB):
        active_log.error(
            "current.json appeared before bootstrap promotion of %s. The existing pointer was left in place.",
            version_id,
        )
        raise PointerConflict("current.json already exists.")

    document = pointer_document(
        version_id=version_id,
        parquet_blob=parquet_blob,
        manifest_blob=manifest_blob,
        previous_version_id=None,
        observation_count=check.observation_count,
        snapshot_count=check.snapshot_count,
        published_at=_timestamp(),
    )
    try:
        store.commit_pointer(dumps_document(document), None)
    except PointerConflict:
        active_log.error(
            "current.json changed while bootstrap was promoting %s. The existing pointer was left in place.",
            version_id,
        )
        raise
    _discard_bootstrap_artifacts(store, active_log)
    _retain_versions(store, active_log, version_id, None)
    active_log.info(
        "Bootstrap validation passed. Committed %s with %s observations, %s snapshots, "
        "earliest %s, latest %s, across %s aircraft. aircraft.parquet was not replaced.",
        version_id,
        check.observation_count,
        check.snapshot_count,
        check.earliest_observed_at,
        check.latest_observed_at,
        check.aircraft_count,
    )
    return ProcessResult(
        "written",
        len(entries),
        snapshots_read,
        snapshots_skipped,
        len(frame),
        0,
        raw_bytes,
    )


def _apply_pending(store, active_log, limits, clock, started, lease, frame, manifest, entries, pending):
    selected, _deferred, rejected = _select_batch(entries, pending, limits)
    for name, _etag in rejected:
        active_log.error(
            "Snapshot %s is larger than the per-run byte limit of %s. It was not downloaded.",
            name,
            limits["max_bytes"],
        )
    if not selected:
        active_log.error(
            "No pending snapshot fits this run. %s remain. current.json was left unchanged.",
            len(pending),
        )
        raise ProcessingBudgetError(
            "Refusing to publish because no pending snapshot fits the per-run limits."
        )

    updates, read_count, skipped_names, raw_bytes, stopped_early = _download_selected(
        store,
        active_log,
        selected,
        limits,
        clock,
        started,
        lease,
    )
    store.renew_lock(lease)
    if not updates and skipped_names:
        active_log.warning(
            "Skipped %s malformed snapshots and had no snapshot to apply. current.json was left unchanged.",
            len(skipped_names),
        )
        return ProcessResult(
            "skipped_malformed",
            len(entries),
            read_count,
            len(skipped_names),
            len(frame),
            len(pending),
            raw_bytes,
        )

    updated_frame, updated_manifest = apply_updates(frame, manifest, updates)
    if len(updated_frame) > limits["max_rows"]:
        active_log.error(
            "Processed table would have %s rows, above the limit of %s. "
            "The committed dataset was left unchanged.",
            len(updated_frame),
            limits["max_rows"],
        )
        raise ProcessingBudgetError(
            f"Refusing to publish {len(updated_frame)} rows because the limit is {limits['max_rows']}."
        )
    return (
        updated_frame,
        updated_manifest,
        updates,
        read_count,
        skipped_names,
        raw_bytes,
        stopped_early,
    )


def _load_committed(store) -> tuple[pd.DataFrame, Manifest, str | None, str | None]:
    if not store.processed_exists(POINTER_BLOB):
        return pd.DataFrame(), empty_manifest(), None, None
    try:
        pointer_bytes, pointer_etag = store.download_processed(POINTER_BLOB)
        pointer = pointer_from_document(json.loads(pointer_bytes))
    except (json.JSONDecodeError, UnicodeError, ValueError, TypeError) as exc:
        raise ProcessingPublicationError(
            "current.json exists but is not a usable dataset pointer. "
            "The legacy aircraft.parquet blob was not read."
        ) from exc
    try:
        parquet_bytes, _etag = store.download_processed(str(pointer["parquet_blob"]))
        manifest_bytes, _manifest_etag = store.download_processed(str(pointer["manifest_blob"]))
        frame = pd.read_parquet(_bytes_buffer(parquet_bytes), engine="pyarrow")
        manifest = manifest_from_document(json.loads(manifest_bytes))
    except Exception as exc:
        raise ProcessingPublicationError(
            "The committed dataset pointer could not be read. "
            "The legacy aircraft.parquet blob was not read."
        ) from exc
    previous = pointer.get("version_id")
    previous_text = None if not isinstance(previous, str) else previous
    return frame, manifest, pointer_etag, previous_text


def _load_bootstrap(store) -> tuple[pd.DataFrame, Manifest, str | None, str | None]:
    if not store.processed_exists(BOOTSTRAP_BLOB):
        return pd.DataFrame(), empty_manifest(), None, None
    try:
        checkpoint_bytes, checkpoint_etag = store.download_processed(BOOTSTRAP_BLOB)
        checkpoint = bootstrap_from_document(json.loads(checkpoint_bytes))
    except (json.JSONDecodeError, UnicodeError, ValueError, TypeError) as exc:
        raise ProcessingPublicationError(
            "bootstrap.json exists but is not a usable checkpoint. "
            "current.json was not created. The legacy aircraft.parquet blob was not read."
        ) from exc
    try:
        parquet_bytes, _etag = store.download_processed(str(checkpoint["parquet_blob"]))
        manifest_bytes, _manifest_etag = store.download_processed(str(checkpoint["manifest_blob"]))
        frame = pd.read_parquet(_bytes_buffer(parquet_bytes), engine="pyarrow")
        manifest = manifest_from_document(json.loads(manifest_bytes))
    except Exception as exc:
        raise ProcessingPublicationError(
            "The bootstrap checkpoint could not be read. "
            "current.json was not created. The legacy aircraft.parquet blob was not read."
        ) from exc
    previous = checkpoint.get("version_id")
    previous_text = None if not isinstance(previous, str) else previous
    return frame, manifest, checkpoint_etag, previous_text


def _listed_snapshots(store):
    entries = [entry for entry in store.list_snapshot_entries() if _is_snapshot_name(entry.name)]
    entries.sort(key=lambda entry: entry.name)
    return entries


def _store_version(store, parquet_blob, manifest_blob, parquet_bytes, manifest_bytes, row_count) -> None:
    store.upload_processed(parquet_blob, parquet_bytes, PARQUET_TYPE)
    store.upload_processed(manifest_blob, manifest_bytes, JSON_TYPE)
    _read_back(store, parquet_blob, manifest_blob, parquet_bytes, manifest_bytes, row_count)


def _loaded_version(store, parquet_blob, manifest_blob):
    parquet_bytes, _etag = store.download_processed(parquet_blob)
    manifest_bytes, _manifest_etag = store.download_processed(manifest_blob)
    frame = pd.read_parquet(_bytes_buffer(parquet_bytes), engine="pyarrow")
    manifest = manifest_from_document(json.loads(manifest_bytes))
    return frame, manifest


def _discard_bootstrap_artifacts(store, active_log) -> None:
    try:
        store.delete_bootstrap_artifacts()
    except Exception as exc:
        active_log.warning(
            "Could not remove bootstrap artifacts (%s). The committed pointer was left as it is.",
            type(exc).__name__,
        )


def _select_batch(entries, pending, limits):
    """Choose a prefix of the pending list that fits this run.

    A snapshot larger than the whole byte limit is rejected and does not block
    later snapshots. Once the count or remaining byte budget is full, the rest
    of the list waits for the next run, in name order.
    """

    by_name = {entry.name: entry for entry in entries}
    selected: list[RawSnapshot] = []
    deferred: list[tuple[str, str]] = []
    rejected: list[tuple[str, str]] = []
    accepted_bytes = 0
    budget_full = False
    for name, etag in pending:
        entry = by_name[name]
        size = max(entry.size_bytes, 0)
        if budget_full:
            deferred.append((name, etag))
            continue
        if size > limits["max_bytes"]:
            rejected.append((name, etag))
            continue
        if len(selected) >= limits["max_snapshots"] or accepted_bytes + size > limits["max_bytes"]:
            budget_full = True
            deferred.append((name, etag))
            continue
        selected.append(RawSnapshot(entry.name, etag, size))
        accepted_bytes += size
    return selected, deferred, rejected


def _download_selected(store, active_log, selected, limits, clock, started, lease):
    updates = []
    read_count = 0
    skipped_names: list[str] = []
    raw_bytes = 0
    stopped_early = False
    for index, entry in enumerate(selected, start=1):
        if clock() - started > limits["max_seconds"]:
            if updates or skipped_names:
                stopped_early = True
                break
            raise ProcessingBudgetError(
                "Refusing to publish because this run has no time left to read a snapshot."
            )
        try:
            raw = store.download_snapshot(entry.name)
        except Exception as exc:
            active_log.error(
                "Could not read snapshot %s (%s). The committed dataset was left unchanged.",
                entry.name,
                type(exc).__name__,
            )
            raise
        raw_bytes += len(raw)
        if raw_bytes > limits["max_bytes"]:
            active_log.error(
                "Raw snapshots downloaded in this run exceed %s bytes. "
                "The committed dataset was left unchanged.",
                limits["max_bytes"],
            )
            raise ProcessingBudgetError(
                f"Refusing to publish because this run downloaded more than {limits['max_bytes']} bytes."
            )
        if index % 10 == 0:
            store.renew_lock(lease)
        try:
            payload = json.loads(raw)
            frame = frame_from_snapshot(entry.name, payload)
        except (json.JSONDecodeError, UnicodeError, ValueError, TypeError) as exc:
            skipped_names.append(entry.name)
            active_log.warning(
                "Skipped malformed snapshot %s (%s).",
                entry.name,
                type(exc).__name__,
            )
            continue
        empty = frame.empty
        updates.append((entry.name, entry.etag, frame, empty))
        read_count += 1
    return updates, read_count, skipped_names, raw_bytes, stopped_early


def _read_back(store, parquet_blob, manifest_blob, parquet_bytes, manifest_bytes, row_count) -> None:
    try:
        stored_parquet, _etag = store.download_processed(parquet_blob)
        stored_manifest, _manifest_etag = store.download_processed(manifest_blob)
    except Exception as exc:
        raise ProcessingPublicationError(
            "The new dataset version could not be read back. current.json was not updated."
        ) from exc
    if stored_parquet != parquet_bytes or stored_manifest != manifest_bytes:
        raise ProcessingPublicationError(
            "The stored dataset version did not match the bytes just uploaded. "
            "current.json was not updated."
        )
    frame = pd.read_parquet(_bytes_buffer(stored_parquet), engine="pyarrow")
    manifest = manifest_from_document(json.loads(stored_manifest))
    _check_version(frame, manifest, row_count)


def _check_version(frame: pd.DataFrame, manifest: Manifest, row_count: int) -> None:
    if len(frame) != row_count:
        raise ProcessingPublicationError("The versioned Parquet row count does not match the manifest.")
    if not frame.empty and "source_snapshot" in frame.columns:
        unknown = set(frame["source_snapshot"].dropna().astype(str)) - set(manifest.names())
        if unknown:
            raise ProcessingPublicationError(
                "The versioned Parquet contains snapshots that are not in the manifest."
            )
    counted = sum(int(entry.get("observations", 0)) for entry in manifest.snapshots.values())
    if counted != len(frame):
        raise ProcessingPublicationError(
            "Manifest observation counts do not add up to the Parquet row count."
        )


def _retain_versions(store, active_log, version_id: str, previous_version: str | None) -> None:
    keep = {version_id}
    if previous_version:
        keep.add(previous_version)
    try:
        existing = store.list_version_ids()
    except Exception as exc:
        active_log.warning(
            "Could not list old dataset versions (%s). The new pointer is already committed.",
            type(exc).__name__,
        )
        return
    for old in existing:
        if old in keep:
            continue
        try:
            store.delete_version(old)
        except Exception as exc:
            active_log.warning(
                "Could not delete dataset version %s (%s). The new pointer is already committed.",
                old,
                type(exc).__name__,
            )


def _limits(read_env: bool, max_snapshots, max_bytes, max_output_bytes, max_rows, max_seconds) -> dict[str, int | float]:
    limits = {
        "max_snapshots": DEFAULT_MAX_SNAPSHOTS if max_snapshots is None else max_snapshots,
        "max_bytes": DEFAULT_MAX_BYTES if max_bytes is None else max_bytes,
        "max_output_bytes": DEFAULT_MAX_OUTPUT_BYTES if max_output_bytes is None else max_output_bytes,
        "max_rows": DEFAULT_MAX_ROWS if max_rows is None else max_rows,
        "max_seconds": DEFAULT_MAX_SECONDS if max_seconds is None else max_seconds,
    }
    if read_env:
        limits["max_snapshots"] = _int_env("PROCESSING_MAX_SNAPSHOTS", int(limits["max_snapshots"]))
        limits["max_bytes"] = _int_env("PROCESSING_MAX_BYTES", int(limits["max_bytes"]))
        limits["max_output_bytes"] = _int_env(
            "PROCESSING_MAX_OUTPUT_BYTES",
            int(limits["max_output_bytes"]),
        )
        limits["max_rows"] = _int_env("PROCESSING_MAX_ROWS", int(limits["max_rows"]))
        limits["max_seconds"] = _int_env("PROCESSING_MAX_SECONDS", int(limits["max_seconds"]))
    for name, value in limits.items():
        if value < 1:
            raise ProcessingBudgetError(f"{name} must be at least 1.")
    return limits


def _bytes_buffer(content: bytes):
    import io

    return io.BytesIO(content)


def _version_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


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
