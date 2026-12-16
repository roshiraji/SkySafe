# Local development

These are the local commands and host procedures that used to live in the README. Production status is in the README. The committed-dataset design is in `incremental_processing.md`. The hosted dashboard is in `dashboard_container.md`. The December 15 experiment is in `anomaly_evaluation.md`.

Do not publish the Function App, change its schedules, retrain the models, or redeploy the Container App from this page unless that change has been approved.

## Bounding box

The default window is the approximate WGS84 extent of Palm Beach County. It is under one square degree, so each OpenSky `/states/all` request costs one credit.

| Edge | Degrees |
| --- | --- |
| South (`OPENSKY_LAMIN`) | 26.32 |
| West (`OPENSKY_LOMIN`) | -80.89 |
| North (`OPENSKY_LAMAX`) | 26.99 |
| East (`OPENSKY_LOMAX`) | -80.03 |

Override any edge in `.env`. The same names are Function App settings.

## Ingest one snapshot on this computer

From the repository root, with the root virtual environment active. This calls OpenSky once and writes the response unchanged.

Windows (PowerShell):

```powershell
$env:PYTHONPATH = "src"
python -m ingestion.opensky_client
```

Linux and macOS:

```bash
PYTHONPATH=src python -m ingestion.opensky_client
```

Each successful response is written to `data/raw/states_YYYYMMDDTHHMMSSffffffZ.json`. The client timeout is `OPENSKY_TIMEOUT` (default 15 seconds). HTTP errors become `OpenSkyAPIError`. Timeouts become `OpenSkyTimeoutError`. A `429` response is read from `X-Rate-Limit-Retry-After-Seconds`, or `Retry-After`. Short waits are retried up to `OPENSKY_MAX_RETRIES`. A long wait, such as a daily credit reset, raises `OpenSkyRateLimitError` instead of blocking. A `401` after a token was issued refreshes the token once and retries.

Leave `OPENSKY_CLIENT_ID` and `OPENSKY_CLIENT_SECRET` empty for anonymous access. Anonymous access has a smaller daily credit bucket and 10-second state resolution. OpenSky no longer accepts username and password. The client uses the OAuth2 client-credentials flow.

## Process local files

Processing reads `data/raw/states_*.json` and writes `data/processed/aircraft.parquet`. It does not score anomalies and it does not write `current.json`.

Windows (PowerShell):

```powershell
$env:PYTHONPATH = "src"
python -m processing.aircraft_processor
```

Linux and macOS:

```bash
PYTHONPATH=src python -m processing.aircraft_processor
```

Rows without an ICAO24 are dropped. Inside one snapshot, duplicate positions keep the first copy. `calculated_vertical_rate_fpm` is stored only when two positions for the same aircraft are more than 0 seconds apart and at most 60 seconds apart. A 30-minute gap still stores an altitude change and a speed change.

## Dashboard

`streamlit run dashboard/app.py` opens http://localhost:8501. The page does not call OpenSky. The sidebar **Data Source** control chooses the table used by every tab:

- **Local Parquet** reads `data/processed/aircraft.parquet`. This is the default when `SKYSAFE_DATA_SOURCE` is unset.
- **Azure Blob Storage** reads `current.json` in `stskysafedev/processed-aircraft` and downloads the Parquet file that pointer names. When `current.json` is absent, it reads the legacy blob `aircraft.parquet`. A pointer that exists but cannot be read does not fall back to the legacy blob.

Set `SKYSAFE_DATA_SOURCE=azure` before launch only when the page should open on the blob. Azure mode does not switch back to the local file when a download fails. `data/processed/aircraft.parquet` and `models/anomaly/*.joblib` are not in Git.

The four tabs are Overview, Aircraft History, Anomaly Analysis, and Data Explorer. The maps stay inside the configured bounding box. Positions are passed as longitude, then latitude. History charts keep a gap longer than 30 minutes from being drawn as one flight. The aircraft list defaults to the identifier with the most saved rows.

The overview map has three modes. **Latest snapshot** draws aircraft from the newest processed collection time. **Observation density** counts saved positions in a date range. **Historical latest positions** keeps one newest saved position per aircraft inside a date range. All three are stored positions.

The collapsed raw section is a local JSON preview. In Azure mode it still reads a file on this computer. It does not read the `raw-aircraft` container.

The sidebar **Time zone** control defaults to Eastern Time (`America/New_York`) and can be switched to UTC. Stored columns, elapsed times, and the held-out model window stay in UTC. Date filters use calendar days in the selected zone. CSV exports include a UTC column and an Eastern Time column. The processed table is cached for 5 minutes. **Refresh Data** clears that cache and reads the selected source again.

Azure mode uses `DefaultAzureCredential`. On a development computer that is the Azure CLI session from `az login`. The account needs **Storage Blob Data Reader** on `processed-aircraft`. Optional variables:

| Variable | Default |
| --- | --- |
| `AZURE_STORAGE_ACCOUNT_NAME` | `stskysafedev` |
| `AZURE_PROCESSED_CONTAINER` | `processed-aircraft` |
| `SKYSAFE_DATA_SOURCE` | `local` |

If Azure mode says credentials are unavailable, run `az login` again and click **Refresh Data**. A permission message means the signed-in account needs Storage Blob Data Reader on `processed-aircraft`. A missing-blob message means neither `current.json` nor the legacy `aircraft.parquet` blob is available. A corrupt-file message means the download succeeded and the bytes were not a Parquet table.

### Anomaly files

Opening the dashboard does not train a model. The December 15 artifacts are loaded from `models/anomaly/` when those files are present on the machine. They are gitignored. The training command reads the current blob, or a local file, and replaces the local artifacts. Running it produces a new experiment. The procedure is optional.

Windows (PowerShell), from the repository root:

```powershell
az login
.\.venv\Scripts\python.exe scripts\train_anomaly_models.py
```

A local file, with no Azure read:

```powershell
.\.venv\Scripts\python.exe scripts\train_anomaly_models.py --local data\processed\aircraft.parquet
```

The command writes `models/anomaly/measurement.joblib`, `models/anomaly/contextual.joblib`, matching metadata JSON, and `reports/anomaly/`. The committed record of the December 15 run remains `docs/anomaly_evaluation.md`.

## Azure Functions on this computer

The timer functions are a separate program from the dashboard. Ingestion calls the same OpenSky client and uploads one JSON blob. Processing reads stored JSON and publishes the committed dataset. Neither function scores anomalies.

Use Python 3.12 inside `azure_functions/.venv`. `azure-functions==1.26.0` requires Python 3.10, 3.11, or 3.12. Do not install `azure_functions/requirements.txt` into the repository-root `.venv` when that environment is Python 3.13 or newer.

```powershell
py -3.12 -m venv azure_functions\.venv
azure_functions\.venv\Scripts\Activate.ps1
python -m pip install -r azure_functions\requirements.txt
Copy-Item azure_functions\local.settings.json.example azure_functions\local.settings.json
```

The example has empty OpenSky secrets. Fill them in only in the gitignored copy. If `local.settings.json` already exists, do not copy the example over it.

`azure_functions/local.settings.json.example` sets `OPENSKY_SCHEDULE` to `0 */10 * * * *` so a local host can be exercised more often. The deployed Function App uses `0 */30 * * * *`. Leave the deployed setting in place. `PROCESSING_SCHEDULE` is `0 10 * * * *` in both places. Both triggers use `run_on_startup=false`.

Azure publishes only the `azure_functions/` folder. Local `func start` imports `../src`. Before a publish, `stage_package.ps1` copies the shared modules into `azure_functions/vendor/src`. That copy is gitignored. `.funcignore` keeps the local virtual environment, `local.settings.json`, and the staging script out of the package. The publish command, and the instruction not to run it again without approval, is in `incremental_processing.md`.

### Azurite and one manual ingestion

Azurite is the local stand-in for Functions host storage. It does not store the aircraft JSON. Install it once, then leave it running:

```powershell
npm install -g azurite
azurite --silent --location $env:TEMP\skysafe-azurite
```

In a second window, from `azure_functions`, with that virtual environment active:

```powershell
func start
```

`func start` lists the functions and does not call OpenSky. This project was run locally with Azure Functions Core Tools 4.16.0. After the list appears, one ingestion from a third window calls OpenSky once and uploads one blob:

```powershell
Invoke-RestMethod -Method Post -Uri "http://localhost:7071/admin/functions/ingest_opensky_states" -ContentType "application/json" -Body "{}"
az storage blob list --account-name stskysafedev --container-name raw-aircraft --auth-mode login --query "[].name" -o tsv
```

### Settings

| Setting | Purpose |
| --- | --- |
| `OPENSKY_SCHEDULE` | Timer NCRONTAB. The example file uses every 10 minutes. The deployed app uses every 30 minutes: `0 */30 * * * *`. |
| `PROCESSING_SCHEDULE` | `0 10 * * * *` on the deployed app. A missing processing schedule can stop the host from indexing the ingest function as well. |
| `AZURE_STORAGE_ACCOUNT_NAME` | Data account `stskysafedev`. Not a key. |
| `AZURE_RAW_CONTAINER` | `raw-aircraft`. |
| `AZURE_PROCESSED_CONTAINER` | `processed-aircraft`. |
| `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET` | Optional OAuth client. Set both or neither. |
| `OPENSKY_LAMIN`, `OPENSKY_LOMIN`, `OPENSKY_LAMAX`, `OPENSKY_LOMAX` | Bounding box. Defaults are Palm Beach County. |
| `OPENSKY_TIMEOUT`, `OPENSKY_MAX_RETRIES`, `OPENSKY_MAX_RETRY_WAIT` | Same limits as the local client. |
| `AzureWebJobsStorage` | Host storage. Local value `UseDevelopmentStorage=true` uses Azurite. Do not point the Azure app's host setting at an aircraft container. |
| `FUNCTIONS_WORKER_RUNTIME` | `python`. |

`BlobSnapshotUploader` uses `DefaultAzureCredential` and `https://stskysafedev.blob.core.windows.net`. The upload sets `overwrite` to false. If that blob name already exists, the function stores a new name with a short suffix. On a development computer, `az login` supplies the credential. In Azure, the Function App uses its own managed identity.

`src/ingestion/azure_blob_uploader.py` is a separate local script. It uploads the newest file in `data/raw/` with `AzureCliCredential`. The timer function does not call that script.

Pinned packages in `azure_functions/requirements.txt`: `azure-functions` 1.26.0, `azure-identity` 1.27.0, `azure-storage-blob` 12.31.1, `requests` 2.34.2, `python-dotenv` 1.2.4, plus `pandas==3.1.1` and `pyarrow==26.0.1` for processing.

### Troubleshooting

- `No module named azure` or `No module named dotenv`: the host is not using `azure_functions\.venv`. Activate that environment and install `azure_functions\requirements.txt` there.
- `azurite` is not recognized: run `npm install -g azurite`, then start it.
- Port 7071 is already in use: stop the other Functions host, or start this one with `func start --port 7072` and use that port in the trigger URL.
- Import error for `ingestion.opensky_client` during a local run: start the host from a checkout that still has `../src`. Before publish, run `stage_package.ps1`.
- OpenSky 401 or 403: set both client id and secret, or clear both for anonymous access.
- OpenSky 429 with a long retry time: daily credits are exhausted. The run stops on purpose.
- Blob upload 403 on this computer: run `az login` again. The function does not use an account key.

### Historical checks

These are records of earlier runs. They are not the 16 December dataset.

| Check | Result |
| --- | --- |
| Local ingestion | Azure Functions Core Tools 4.16.0, the Python 3.12 environment, and Azurite. A manual trigger retrieved 4 state vectors. Blob Storage returned HTTP 201 for `states_20261114T005615733086Z.json`. |
| Cloud ingestion | The timer fired at 01:30:00 UTC on 14 November 2026 and wrote `states_20261114T013000044556Z.json` to `raw-aircraft`. |

The 16 December committed dataset is described in the README and in `incremental_processing.md`.
