# Incremental processing

SkySafe's hourly job turns saved OpenSky JSON into the table the dashboard reads. It does not call OpenSky. This document describes the local implementation. It has not been deployed, and it does not write to Azure.

## Previous architecture

`process_aircraft_snapshots` listed every `states_*.json` blob, downloaded all of them, and built one Parquet file in memory. A successful run replaced `aircraft.parquet`. The run refused to start when the raw archive was larger than 2,000 snapshots or 64 MiB (`PROCESSING_MAX_SNAPSHOTS` and `PROCESSING_MAX_BYTES`). Those limits applied to the whole archive, so the job would eventually stop accepting new history even though each hour adds only a few snapshots.

The processed table did not record which raw file a row came from. Duplicate positions were collapsed on ICAO24, position time, longitude, and latitude, including positions that came from different snapshots. A failed download or upload left the previous `aircraft.parquet` in place. A lease on `aircraft.processing.lock` stopped two runs from writing at once.

## New architecture

Each run lists the raw container and compares blob names and ETags with a manifest. It downloads only snapshots that are missing from the manifest or whose ETag changed. It loads the committed Parquet file, merges those snapshots, recalculates trajectory columns for the affected aircraft, and publishes a new version. When nothing changed, the run returns without uploading.

Publication uses three names in `processed-aircraft`:

| Blob | Role |
| --- | --- |
| `versions/<version-id>/aircraft.parquet` | The table for that version. |
| `versions/<version-id>/manifest.json` | The raw snapshots included in that table. |
| `current.json` | The pointer to the committed version. |

Both version files are uploaded and read back before `current.json` is updated. The pointer write is conditional. The first pointer is created only if `current.json` is absent. A later pointer write sends the ETag read at the start of the run and succeeds only if that ETag still matches. A conflict leaves the previous pointer in place.

The legacy blob `aircraft.parquet` is not replaced. Readers use `current.json` when it exists. When that blob is absent, they read `aircraft.parquet`. When `current.json` exists but cannot be parsed, or the version it names cannot be read, readers raise an error and do not open the legacy blob.

The timer schedule is unchanged: ingestion at second 0 every 30 minutes, processing at second 0 of minute 10 every hour.

## Manifest

`manifest.json` is schema version 1:

```json
{
  "schema": 1,
  "version_id": "20261216T021000000000Z-ab12cd34",
  "snapshots": [
    {
      "name": "states_20261216T013000000000Z.json",
      "etag": "\"0x8D...\"",
      "observations": 12,
      "empty": false
    }
  ]
}
```

`current.json` is schema version 1:

```json
{
  "schema": 1,
  "version_id": "20261216T021000000000Z-ab12cd34",
  "parquet_blob": "versions/20261216T021000000000Z-ab12cd34/aircraft.parquet",
  "manifest_blob": "versions/20261216T021000000000Z-ab12cd34/manifest.json",
  "previous_version_id": "20261216T011000000000Z-00112233",
  "observation_count": 22000,
  "snapshot_count": 1500,
  "published_at": "2026-12-16T02:10:00+00:00"
}
```

An empty snapshot is stored with `observations` 0 and `empty` true. It is not downloaded again while its ETag is unchanged. A malformed snapshot is not written into the manifest, so a later run tries it again. A snapshot larger than the per-run byte limit is not downloaded and does not stop a smaller snapshot later in the list.

## Observation identity

Each processed row from this job has `source_snapshot`, the raw blob name. Inside one snapshot, rows with the same ICAO24, position time, longitude, and latitude keep the first copy. The same position from a different snapshot is kept, because the snapshot name is part of the duplicate key.

Running the job again with the same ETags does not append those rows. The snapshot is already in the manifest, so it is not downloaded.

If the raw blob is replaced and its ETag changes, the job removes every row whose `source_snapshot` is that blob name and inserts the rows from the new bytes. The old and new copies are not both kept.

Trajectory columns are cleared and recalculated for every aircraft that gained or lost a row. That includes the following saved position when a late snapshot arrives between two existing positions. `calculated_vertical_rate_fpm` is still stored only when the gap is greater than 0 seconds and at most 60 seconds. A gap of 30 minutes still produces an altitude change and a speed change, and it does not produce a vertical rate.

## Checkpointing and idempotency

The manifest is the checkpoint. A snapshot is checkpointed only when its version is the one named by `current.json`. Uploading a version that never becomes current does not count as processed.

The processing lease is unchanged: `aircraft.processing.lock`, 60 seconds, renewed while the run is reading, released at the end. If the process stops, the lease expires and a later run can start. A run that cannot acquire the lease returns without writing.

A download error, a Parquet file over the output limit, a table over the row limit, or a pointer conflict does not move `current.json`. The previous committed version stays readable. A read-back mismatch also refuses the pointer update.

After a successful pointer update, the run keeps the new version and the previous version. Older version prefixes under `versions/` are deleted. Two retained versions are the rollback window. Deletion happens only after the pointer commit. A failure to delete an old version does not undo the commit.

## Data lineage

The row's `source_snapshot` value is the raw blob name. The manifest entry for that name stores the ETag that was applied and how many rows that snapshot contributed. The pointer ties a Parquet file to the manifest that describes it. The legacy `aircraft.parquet` blob has no snapshot column and is not used to decide which raw files are already processed.

## Migration

Do not delete `aircraft.parquet`. The existing file does not identify every raw snapshot, so the first incremental runs rebuild history from the raw container rather than from that file.

The function is not deployed by this change. After a reviewed publish, each hourly run applies a bounded batch of pending snapshots. With the default limit of 200 snapshots per run, a 1,514-file archive would take eight runs to catch up if each file also fits the 8 MiB byte budget. That catch-up count is arithmetic on the previously reported archive size. It was not measured against Azure.

Before treating the new table as the source for anomaly work, compare its row count and a sample of aircraft with the legacy file. The saved Isolation Forest models are not retrained by processing or by the dashboard.

Rollback to the previous incremental version: call `republish_existing_version` with that version id and the current pointer ETag, while holding the processing lease. The version files must still be present. This does not rebuild rows.

Rollback to the legacy file is an operator action: remove `current.json`. Readers use `aircraft.parquet` only when the pointer blob is absent. A pointer that is present but unreadable does not fall back.

## Resource limits

These settings bound one execution. They do not cap the size of the raw archive.

| Setting | Default | What it limits |
| --- | --- | --- |
| `PROCESSING_MAX_SNAPSHOTS` | 200 | New or changed snapshots applied in one run. |
| `PROCESSING_MAX_BYTES` | 8 MiB | Raw JSON downloaded in one run. A single blob larger than this is skipped for that run. |
| `PROCESSING_MAX_OUTPUT_BYTES` | 64 MiB | Versioned Parquet file. Over the limit, the pointer stays put. |
| `PROCESSING_MAX_ROWS` | 250,000 | Rows in the merged table. Over the limit, the pointer stays put. |
| `PROCESSING_MAX_SECONDS` | 480 | Wall time while reading snapshots. Snapshots already parsed in that run can still be published. |

The Flex Consumption plan for this app is 512 MB. The consolidated Parquet file is still read into memory and written out again whenever new snapshots are applied. This is incremental raw processing, not a partitioned data lake. Steady-state runs still pay the cost of rewriting the accumulated table. They avoid re-downloading the raw archive.

## Measured local benchmark

`scripts/benchmark_incremental.py` built 40 small JSON snapshots in memory, plus one extra snapshot for the update. It did not read Azure and did not use the 1,514-file archive. One run on this machine reported:

| Run | Raw files downloaded | Raw bytes | Seconds | Observations |
| --- | --- | --- | --- | --- |
| Full rebuild of all 41 snapshots | 41 | 7,045 | 0.350 | 41 |
| Incremental bootstrap of the first 40 | 40 | 6,874 | 0.269 | 40 |
| Incremental run with no new data | 0 | 0 | 0.004 | 40 |
| Incremental run with one new snapshot | 1 | 171 | 0.024 | 41 |

The full rebuild and the incremental result both ended at 41 observations. These times are one local run, not a production measurement. They do not include Azure latency.

## Theoretical production savings

A previous inventory reported about 1,514 raw snapshots and about 6 MB. That inventory was not re-downloaded for this benchmark. If the hourly job still rebuilt the whole archive, every run would list and download those 1,514 files and about 6 MB. After catch-up, an incremental hour would download only the snapshots that arrived since the last run. At the 30-minute ingestion schedule that is about two files, plus a read and rewrite of the consolidated Parquet file (the last verified table had 22,364 observations). The raw-download savings are theoretical until the job runs against Azure. The Parquet rewrite cost remains.

## Known limitations

- The whole processed table is loaded and written on every run that applies snapshots.
- Only the current version and the previous version are kept. Older versions are deleted after a successful commit.
- A raw blob larger than `PROCESSING_MAX_BYTES` is skipped until the limit is raised or the blob is replaced with a smaller object. It is not marked processed.
- Malformed JSON is retried on the next run because it is not added to the manifest.
- The local command `python -m processing.aircraft_processor` still rebuilds `data/processed/aircraft.parquet` from `data/raw`. It does not write `current.json`.
- Anomaly models and thresholds are unchanged. Processing does not score rows.

## Deployment

Do not publish this function until the migration above has been reviewed. Nothing in this change deploys the Function App, changes Azure permissions, or writes blobs.

When a publish is approved:

1. Leave `aircraft.parquet` in place.
2. Keep `OPENSKY_SCHEDULE=0 */30 * * * *` and `PROCESSING_SCHEDULE=0 10 * * * *`.
3. Set `AZURE_PROCESSED_CONTAINER=processed-aircraft` if it is not already set.
4. Stage and publish from `azure_functions` with the existing package script. The staged processing package includes `incremental.py`.
5. Watch the first runs. They should log how many snapshots were read and which version was committed. `current.json` appears only after a version is checked.
6. Confirm the dashboard Azure source shows the versioned blob name and a row count that you have compared with the legacy file.

The managed identity still needs Storage Blob Data Contributor on `processed-aircraft` before a cloud run can write versions, the pointer, or the lock. That role is not granted by this change.
