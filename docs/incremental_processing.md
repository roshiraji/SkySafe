# Incremental processing

SkySafe's hourly job turns saved OpenSky JSON into the table the dashboard reads. It does not call OpenSky. The job is running in production. On 16 December 2026, `current.json` named version `20261216T221010228320Z-128d9d53`: 23,130 observations, 7,575 aircraft, and 1,580 committed snapshots. `bootstrap.json` was absent. The legacy `aircraft.parquet` blob was not rewritten.

## Previous architecture

`process_aircraft_snapshots` listed every `states_*.json` blob, downloaded all of them, and built one Parquet file in memory. A successful run replaced `aircraft.parquet`. The run refused to start when the raw archive was larger than 2,000 snapshots or 64 MiB (`PROCESSING_MAX_SNAPSHOTS` and `PROCESSING_MAX_BYTES`). Those limits applied to the whole archive, so the job would eventually stop accepting new history even though each hour adds only a few snapshots.

The processed table did not record which raw file a row came from. Duplicate positions were collapsed on ICAO24, position time, longitude, and latitude, including positions that came from different snapshots. A failed download or upload left the previous `aircraft.parquet` in place. A lease on `aircraft.processing.lock` stopped two runs from writing at once.

## New architecture

Each run lists the raw container and compares blob names and ETags with a manifest. It downloads only snapshots that are missing from the manifest or whose ETag changed. When `current.json` is absent, it loads the table named by `bootstrap.json`, or an empty table on the first run. When `current.json` exists, it loads that committed table. It merges the new snapshots, recalculates trajectory columns for the affected aircraft, and writes a new version. When nothing changed, the run returns without uploading.

Publication uses these names in `processed-aircraft`:

| Blob | Role |
| --- | --- |
| `bootstrap/versions/<version-id>/aircraft.parquet` | Private table while the raw archive is still being caught up. |
| `bootstrap/versions/<version-id>/manifest.json` | Snapshots applied to that private table. |
| `bootstrap.json` | Pointer to the latest private table. Dashboard and training readers do not open it. |
| `versions/<version-id>/aircraft.parquet` | The table for a committed version. |
| `versions/<version-id>/manifest.json` | The raw snapshots included in that committed table. |
| `current.json` | The pointer to the committed version. |

Both files for a version are uploaded and read back before the pointer that names them is updated. `bootstrap.json` and `current.json` use the same conditional write. The first copy of each blob is created only when it is absent. A later write sends the ETag read at the start of the run and succeeds only if that ETag still matches. A conflict leaves the previous blob in place.

`current.json` is created only after bootstrap validation succeeds. A partial batch, a snapshot limit, a byte limit, a row limit, a time limit, a failed download, or a malformed snapshot does not create it. While it is absent, the dashboard and `scripts/train_anomaly_models.py` keep reading `aircraft.parquet`.

The legacy blob `aircraft.parquet` is not replaced. Readers use `current.json` when it exists. When that blob is absent, they read `aircraft.parquet`. They do not read `bootstrap.json`. When `current.json` exists but cannot be parsed, or the version it names cannot be read, readers raise an error and do not open the legacy blob.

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

Before `current.json` exists, `bootstrap.json` is the checkpoint. A snapshot is checkpointed when a bootstrap version that contains it is named by `bootstrap.json`. The next hour loads that manifest and downloads only names that are missing or whose ETag changed. Restarting the Function App does not clear `bootstrap.json`. The lease expires after 60 seconds, and the following run continues from the checkpoint.

`bootstrap.json` is schema version 1:

```json
{
  "schema": 1,
  "version_id": "20261216T031000000000Z-ab12cd34",
  "parquet_blob": "bootstrap/versions/20261216T031000000000Z-ab12cd34/aircraft.parquet",
  "manifest_blob": "bootstrap/versions/20261216T031000000000Z-ab12cd34/manifest.json",
  "previous_version_id": "20261216T021000000000Z-00112233",
  "observation_count": 4000,
  "snapshot_count": 400,
  "updated_at": "2026-12-16T03:10:00+00:00",
  "pending_snapshot_count": 1141
}
```

Uploading a bootstrap version that never becomes the blob named by `bootstrap.json` does not count as processed. A corrupt `bootstrap.json` is not replaced from `aircraft.parquet`, and it does not create `current.json`.

After promotion, the manifest named by `current.json` is the checkpoint. A download error, a Parquet file over the output limit, a table over the row limit, or a pointer conflict does not move `current.json`. A read-back mismatch also refuses the pointer update. Failed validation refuses promotion and leaves the bootstrap checkpoint in place.

The processing lease is unchanged: `aircraft.processing.lock`, 60 seconds, renewed while the run is reading, released at the end. If the process stops, the lease expires and a later run can start. A run that cannot acquire the lease returns without writing.

After a successful `current.json` update, the run keeps the new version and the previous committed version. Older prefixes under `versions/` are deleted. Prefixes under `bootstrap/` are not part of that cleanup. They are removed only after `current.json` has been committed. If that cleanup fails, the next run that sees `current.json` tries the cleanup again. Two retained committed versions are the rollback window for incremental history. Deletion happens only after the pointer commit. A failure to delete an old version does not undo the commit.

## Data lineage

The row's `source_snapshot` value is the raw blob name. The manifest entry for that name stores the ETag that was applied and how many rows that snapshot contributed. The pointer ties a Parquet file to the manifest that describes it. The legacy `aircraft.parquet` blob has no snapshot column and is not used to decide which raw files are already processed.

## Migration

Do not delete `aircraft.parquet`. The existing file does not identify every raw snapshot, so bootstrap rebuilds history from the raw container rather than from that file. The job never uploads `aircraft.parquet`.

A read-only inventory on 15 Dec 2026 listed **1,541** `states_*.json` blobs in `raw-aircraft`, **6,034,280 bytes** in total. The largest blob was 13,730 bytes, so none of them exceed the 8 MiB per-run byte limit. `processed-aircraft` contained `aircraft.parquet` at **1,413,734 bytes**, last modified **2026-12-16T02:10:44Z**, and the empty lock blob. There was no `current.json` and no `versions/` prefix. The dashboard had loaded that legacy file as 22,670 observations. This job does not require the new table to have that same row count. Positions that match across snapshots are kept.

With `PROCESSING_MAX_SNAPSHOTS` at 200, the starting archive takes **8 hourly runs** to land in one manifest. Runs 1 through 7 each checkpoint 200 of those files in `bootstrap.json` and do not create `current.json`. Run 8 reads the remaining 141 files from that inventory. About two new ingestion files arrive each hour and sort after the backlog, so they fit in the last batch unless a run stops early. The clock time from the first minute-10 execution to the eighth is **7 hours**. `current.json` appears at the end of the run whose fresh listing matches the manifest and whose validation passes. Until that log line, the dashboard continues to read `aircraft.parquet`.

This duration is arithmetic on the 15 Dec 2026 inventory and the 200-snapshot cap. It was not executed against Azure.

Before promotion, the run lists the raw container again. A new blob or a changed ETag stays pending and blocks promotion until that snapshot has been applied. Validation then checks:

- Every listed snapshot name is in the manifest with the same ETag.
- Manifest observation counts match the Parquet row count, per snapshot and in total.
- Required dashboard and model columns are present, with numeric measurements, timestamp columns, boolean `on_ground`, and text `icao24` and `source_snapshot`.
- At least one observation timestamp exists, and the earliest is not after the latest.
- Latitude is within -90 to 90 and longitude is within -180 to 180 where a coordinate is present. Missing coordinates are allowed.
- Measurement columns that are present are finite.
- Every aircraft history agrees with the stored time gap, and `calculated_vertical_rate_fpm` follows the existing 60-second rule.

An empty raw listing does not create `current.json`. A failed check leaves `bootstrap.json` in place and leaves `aircraft.parquet` as the readable dataset. The saved Isolation Forest models are not retrained. `source_snapshot` is not a model feature.

After that first `current.json` write, later hours use the normal incremental path. A partial steady-state run can move `current.json`, because that version still contains the previously committed history plus the snapshots read in that run.

## Resource limits

These settings bound one execution. They do not cap the size of the raw archive.

| Setting | Default | What it limits |
| --- | --- | --- |
| `PROCESSING_MAX_SNAPSHOTS` | 200 | New or changed snapshots applied in one run. |
| `PROCESSING_MAX_BYTES` | 8 MiB | Raw JSON downloaded in one run. A single blob larger than this is skipped for that run. |
| `PROCESSING_MAX_OUTPUT_BYTES` | 64 MiB | Versioned Parquet file. Over the limit, the pointer stays put. |
| `PROCESSING_MAX_ROWS` | 250,000 | Rows in the merged table. Over the limit, the pointer stays put. |
| `PROCESSING_MAX_SECONDS` | 480 | Wall time while reading snapshots. During bootstrap, snapshots already parsed are written to `bootstrap.json` and `current.json` is not created. After promotion, snapshots already parsed can be committed. |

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

- The whole processed table is loaded and written on every run that applies snapshots. Partitioned Parquet storage is future work. It is not the current layout.
- Only the current version and the previous version are kept. Older versions are deleted after a successful commit.
- A raw blob larger than `PROCESSING_MAX_BYTES` is skipped until the limit is raised or the blob is replaced with a smaller object. It is not marked processed.
- Malformed JSON is retried on the next run because it is not added to the manifest. Recording a validation result for a malformed snapshot, so later runs do not retry it blindly, is future work. While `current.json` is absent, a malformed snapshot also blocks promotion.
- A latitude or longitude outside the valid range blocks promotion. The collection box is not used as that check.
- The local command `python -m processing.aircraft_processor` still rebuilds `data/processed/aircraft.parquet` from `data/raw`. It does not write `current.json` or `bootstrap.json`.
- Anomaly models and thresholds are unchanged. Processing does not score rows.
- Only the current committed version and the previous one are kept. `republish_existing_version` can point `current.json` at that previous version. It cannot restore the legacy file.

## Deployment

The Function App is already running this package. Schedules and the Function App identity were not changed for the dashboard deployment. That identity has Storage Blob Data Contributor on `raw-aircraft` and `processed-aircraft`. The role covers `bootstrap.json`, `bootstrap/versions/`, `versions/`, `current.json`, and the lease. Do not add another role assignment.

`PROCESSING_SCHEDULE` is `0 10 * * * *`. Do not publish again unless a code change is approved.

Do not run this publish unless a code change is approved:

```powershell
cd C:\Cursor-Git\SkySafe\azure_functions
.\stage_package.ps1
func azure functionapp publish func-skysafe-rrajimon --build remote
```

Promotion has completed. `current.json` is present, and `bootstrap.json` is not. The legacy blob was not rewritten. A read-only check is:

```powershell
az storage blob list --account-name stskysafedev --container-name processed-aircraft --auth-mode login --query "[].{name:name, bytes:properties.contentLength, modified:properties.lastModified}" -o table
```

`aircraft.parquet` should remain 1,413,734 bytes with last modified `2026-12-16T02:10:44Z` until some later, separate action rewrites it. This job does not rewrite it.

Stream the processing log:

```powershell
az webapp log tail --resource-group rg-skysafe-dev --name func-skysafe-rrajimon
```

During catch-up the processing line says a bootstrap checkpoint was saved and gives the pending snapshot count. `current.json` is in place only after a line that says bootstrap validation passed and includes the observation count, snapshot count, earliest observation, and latest observation. Compare that observation count with the legacy 22,670 before using the new table for anomaly work. The counts can differ because positions from different snapshots are kept.

### Rollback

Stop the processing timer before removing a pointer. Otherwise the next hour starts again.

```powershell
az functionapp config appsettings set --resource-group rg-skysafe-dev --name func-skysafe-rrajimon --settings AzureWebJobs.process_aircraft_snapshots.Disabled=true
```

Wait until no processing invocation is running. The lease expires after 60 seconds. If `current.json` exists and the dashboard should return to the legacy table, delete only that pointer:

```powershell
az storage blob delete --account-name stskysafedev --container-name processed-aircraft --name current.json --auth-mode login
az storage blob list --account-name stskysafedev --container-name processed-aircraft --auth-mode login --query "[].{name:name, bytes:properties.contentLength, modified:properties.lastModified}" -o table
```

Leave `aircraft.parquet` in place. Do not upload a replacement `current.json`. A pointer that exists but cannot be read does not fall back to the legacy file. Refresh the dashboard and confirm the resolved blob is `aircraft.parquet`.

Leave the processing function disabled. Enabling it again, after promotion has already deleted `bootstrap.json`, starts a new bootstrap from an empty checkpoint. The dashboard reads `aircraft.parquet` until that new bootstrap validates and publishes. `bootstrap.json` itself is not read by the dashboard, so deleting it is only a way to discard catch-up progress.

Code rollback is a second publish of the ingestion package that is running now. This app uses Recreate, so there is no deployment slot. `republish_existing_version` can point `current.json` at the previous incremental version only while that version's files still exist. It does not restore the legacy table.
