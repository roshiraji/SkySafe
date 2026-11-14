# SkySafe

SkySafe ingests aircraft state vectors from the [OpenSky Network](https://opensky-network.org/) REST API for a configurable geographic bounding box, cleans those snapshots, and displays the saved results. The default box is Palm Beach County, Florida. A timer function in Azure uploads raw snapshots to Blob Storage. A second timer function, implemented locally and not yet published, rebuilds the processed Parquet dataset from those snapshots.

Anomaly detection is not implemented. Processing converts units and calculates changes between saved observations. It does not label aircraft or predict outcomes.

## Layout

```
SkySafe/
├── src/
│   ├── ingestion/
│   │   ├── opensky_client.py
│   │   └── azure_blob_uploader.py
│   └── processing/
│       └── aircraft_processor.py
├── data/
│   ├── raw/            # timestamped OpenSky JSON responses
│   └── processed/      # aircraft.parquet used by the dashboard
├── dashboard/
│   └── app.py
├── azure_functions/     # ingestion is published; processing is not yet
│   ├── function_app.py
│   ├── ingest_job.py
│   ├── blob_upload.py
│   ├── process_job.py
│   ├── processed_store.py
│   ├── host.json
│   ├── requirements.txt          # Python 3.12 function dependencies
│   ├── local.settings.json.example
│   ├── stage_package.ps1
│   └── .venv/                    # local Python 3.12 environment; not committed
├── tests/
├── .env                # local only; not committed
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Python 3.11 or newer is required. Credentials are read from the environment. Nothing in the repository contains an API secret.

Windows (PowerShell):

```powershell
mkdir SkySafe
cd SkySafe
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Linux and macOS:

```bash
mkdir SkySafe
cd SkySafe
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Create an API client on the OpenSky account page and put the id and secret in `.env`:

```
OPENSKY_CLIENT_ID=your_client_id
OPENSKY_CLIENT_SECRET=your_client_secret
```

Leave both values empty to call the API anonymously. Anonymous access has a smaller daily credit bucket and 10-second state resolution. OpenSky no longer accepts username/password basic authentication; the client uses the OAuth2 client-credentials flow and sends `Authorization: Bearer <token>`.

## Bounding box

The default window is the approximate WGS84 extent of Palm Beach County:

| Edge | Degrees |
| --- | --- |
| South (`OPENSKY_LAMIN`) | 26.32 |
| West (`OPENSKY_LOMIN`) | -80.89 |
| North (`OPENSKY_LAMAX`) | 26.99 |
| East (`OPENSKY_LOMAX`) | -80.03 |

That area is under one square degree, so each `/states/all` request costs one OpenSky credit. Override any edge in `.env`.

## Ingest

From the project root, with the virtual environment active.

Windows (PowerShell):

```powershell
$env:PYTHONPATH = "src"
python -m ingestion.opensky_client
```

Linux and macOS:

```bash
PYTHONPATH=src python -m ingestion.opensky_client
```

Each successful response is written, unmodified, to `data/raw/states_YYYYMMDDTHHMMSSffffffZ.json`. The client sets a request timeout (`OPENSKY_TIMEOUT`, default 15 seconds). HTTP errors become `OpenSkyAPIError`. Timeouts become `OpenSkyTimeoutError`. A `429` response is read from `X-Rate-Limit-Retry-After-Seconds` (or `Retry-After`). Short waits are retried up to `OPENSKY_MAX_RETRIES`. A long wait, such as a daily credit reset, raises `OpenSkyRateLimitError` instead of blocking. A `401` after a token was issued refreshes the token once and retries.

## Process

Processing reads `data/raw/states_*.json` and writes `data/processed/aircraft.parquet`. Run it after one or more ingests. It does not score anomalies.

Windows (PowerShell), from the project root with the virtual environment active:

```powershell
$env:PYTHONPATH = "src"
python -m processing.aircraft_processor
```

Linux and macOS:

```bash
PYTHONPATH=src python -m processing.aircraft_processor
```

## Dashboard

The dashboard shows saved aircraft observations. It is not a live track. The sidebar **Data Source** control chooses one of two tables, and every page uses that table:

- **Local Parquet** reads `data/processed/aircraft.parquet`. This is the default.
- **Azure Blob Storage** downloads `aircraft.parquet` from `stskysafedev/processed-aircraft`.

Set `SKYSAFE_DATA_SOURCE=azure` before launch only when the page should open on the blob. Any other value, including an unset variable, opens the local file. Azure mode does not switch back to the local file when a download fails.

The map, aircraft dropdown, altitude history, ground-speed history, and change table are the same in both modes. The map is centered at latitude 26.7, longitude -80.2. Hover a marker for callsign, ICAO24, altitude, and ground speed. History charts keep a gap longer than 30 minutes from being drawn as one flight. Anomaly detection is not implemented. A collapsed section still shows the newest local raw JSON snapshot. The page does not call OpenSky.

The sidebar shows when the Parquet data was last updated and when the dashboard loaded that copy. Those times are different. **Data updated** is the local file time or the blob's last-modified time in UTC. **Dashboard loaded** is when this Streamlit process read it. The processed table is cached for 5 minutes. **Refresh Data** clears only that cache and reads the selected source again.

Azure mode uses `DefaultAzureCredential`. On this computer that is the Azure CLI session from `az login`. The dashboard needs **Storage Blob Data Reader** on `processed-aircraft`. It does not use a storage account key. Optional environment variables:

| Variable | Default |
| --- | --- |
| `AZURE_STORAGE_ACCOUNT_NAME` | `stskysafedev` |
| `AZURE_PROCESSED_CONTAINER` | `processed-aircraft` |
| `SKYSAFE_DATA_SOURCE` | `local` |

Windows (PowerShell), from the project root:

```powershell
az login
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

The same launch works without activating the environment first:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Streamlit opens http://localhost:8501. Stop it with Ctrl+C.

If Azure mode says credentials are unavailable, run `az login` again and click **Refresh Data**. A permission message means the signed-in account needs Storage Blob Data Reader on `processed-aircraft`. A missing-blob message means the processing function has not written `aircraft.parquet` yet. A corrupt-file message means the download succeeded and the bytes were not a Parquet table. The local file missing message stays on Local Parquet and does not imply an Azure failure.

## Azure Functions ingestion

The timer function is a separate program from the Streamlit dashboard. After publication it would call the same OpenSky client, keep the API JSON unchanged, and upload a new blob. It does not run anomaly detection, and this repository does not deploy the dashboard.

### What has been verified

Three different checks are easy to mix up:

| Check | Result |
| --- | --- |
| Automated tests | 72 pytest tests passed. OpenSky and Blob Storage are mocked. These tests do not call the network. |
| Local ingestion | Succeeded with Azure Functions Core Tools 4.16.0, the Python 3.12 virtual environment in `azure_functions/.venv`, and Azurite. A manual trigger of `ingest_opensky_states` retrieved 4 state vectors. Blob Storage returned HTTP 201 for `states_20261114T005615733086Z.json`. |
| Cloud ingestion | Published to `func-skysafe-rrajimon`. The timer fired at 01:30:00 UTC on 14 November 2026 and wrote `states_20261114T013000044556Z.json` to `raw-aircraft`. The deployed schedule is `0 */30 * * * *`. |
| Cloud processing | Implemented and tested locally. It has not been published, and `processed-aircraft` does not yet receive `aircraft.parquet` from Azure. |

### Architecture

```text
OPENSKY_SCHEDULE (deployed: every 30 minutes, UTC)
    -> ingest_opensky_states
    -> OpenSkyClient.fetch_states() for the Palm Beach County box
    -> original JSON, named states_YYYYMMDDTHHMMSSffffffZ.json
    -> Blob container raw-aircraft on stskysafedev

PROCESSING_SCHEDULE (not published yet: minute 10 of every hour, UTC)
    -> process_aircraft_snapshots
    -> read states_*.json from raw-aircraft
    -> same cleaning and movement calculations as the local processor
    -> Blob aircraft.parquet in processed-aircraft
```

`function_app.py` registers two Python v2 timer triggers. Ingestion uses `OPENSKY_SCHEDULE`. The running Function App is set to `0 */30 * * * *`. Processing uses `PROCESSING_SCHEDULE`, intended to be `0 10 * * * *`. Both use `run_on_startup=false`, so starting the host does not call OpenSky or rebuild Parquet. `ingest_job.py` performs one fetch and one upload. `blob_upload.py` writes the JSON snapshot. `process_job.py` reads stored JSON only.

Azure publishes only the `azure_functions/` folder. Local `func start` imports `../src`. Before a publish, `stage_package.ps1` copies `src/ingestion/opensky_client.py` and `src/processing/aircraft_processor.py` into `azure_functions/vendor/src`. That copy is gitignored and is what the cloud package imports. `.funcignore` keeps the local virtual environment, `local.settings.json`, and the staging script out of the package.

### OpenSky workflow

Each run uses `OpenSkyConfig.from_env()` and the Palm Beach bounding box (`OPENSKY_LAMIN` 26.32, `OPENSKY_LOMIN` -80.89, `OPENSKY_LAMAX` 26.99, `OPENSKY_LOMAX` -80.03). The area is under one square degree, so each `/states/all` call costs one OpenSky credit. The deployed 30-minute schedule is about 48 requests per day.

The client retries a short HTTP 429 at most twice, and only when the suggested wait is 5 seconds or less. A long wait is logged and the run stops. The function does not add another retry loop.

Leave `OPENSKY_CLIENT_ID` and `OPENSKY_CLIENT_SECRET` empty for anonymous access. Anonymous access has a smaller daily credit bucket and 10-second state resolution. Set both values together for authenticated calls. Keep them in `azure_functions/local.settings.json` or in Function App settings. Do not commit them.

### Blob Storage

`BlobSnapshotUploader` uses `DefaultAzureCredential` and the account URL `https://stskysafedev.blob.core.windows.net`. The container comes from `AZURE_RAW_CONTAINER` (`raw-aircraft`). The upload sets `overwrite` to false and content type `application/json`. If that blob name already exists, the function stores a new name with a short suffix and leaves the original blob in place.

On this computer, `az login` supplies the credential. In Azure, the Function App must use its own system-assigned managed identity. Your user permissions are not the identity the published function will use.

`AzureWebJobsStorage` is host storage for the Functions runtime. Locally it is `UseDevelopmentStorage=true`, which means Azurite. Permission to write `raw-aircraft` does not grant host storage access, and the host storage setting must stay separate from the aircraft container.

`src/ingestion/azure_blob_uploader.py` is a separate local script. It uploads the newest file in `data/raw/` with `AzureCliCredential`. The timer function does not call that script.

### Local Python 3.12 environment

Use a virtual environment inside `azure_functions/`. `azure-functions==1.26.0` requires Python 3.10, 3.11, or 3.12. The environment used for the successful local run is Python 3.12.10. Do not install `azure_functions/requirements.txt` into the repository-root `.venv`. That environment is for the dashboard and pytest, and on this machine it is Python 3.14, which cannot install `azure-functions==1.26.0`.

From the repository root in PowerShell, create the function environment once:

```powershell
py -3.12 -m venv azure_functions\.venv
azure_functions\.venv\Scripts\Activate.ps1
python -m pip install -r azure_functions\requirements.txt
```

The pinned packages, all compatible with Python 3.12, are:

| Package | Version |
| --- | --- |
| `azure-functions` | 1.26.0 |
| `azure-identity` | 1.27.0 |
| `azure-storage-blob` | 12.31.1 |
| `requests` | 2.34.2 |
| `python-dotenv` | 1.2.4 |

If `azure_functions/local.settings.json` does not exist yet, copy the example. The example has empty OpenSky secrets. Fill them in only in the gitignored copy.

```powershell
Copy-Item azure_functions\local.settings.json.example azure_functions\local.settings.json
```

The example sets `languageWorkers.python.defaultExecutablePath` to `.venv\Scripts\python.exe`. Activate `azure_functions\.venv` before `func start` as well. The successful local run used that activated Python 3.12 environment. If `local.settings.json` already exists, add that `languageWorkers` block yourself instead of copying the example over it.

### Azurite

Azurite is the local stand-in for the Functions host storage account. The timer trigger records schedule state there. It does not store the aircraft JSON. Install it once if PowerShell cannot find the command, then start it and leave that window open:

```powershell
npm install -g azurite
azurite --silent --location $env:TEMP\skysafe-azurite
```

### Start the host and trigger one ingestion

Azure Functions Core Tools v4 is required. This project was run with 4.16.0. In a second PowerShell window:

```powershell
cd azure_functions
.\.venv\Scripts\Activate.ps1
func --version
func start
```

`func start` lists `ingest_opensky_states` and does not call OpenSky. After that list appears, run one ingestion from a third window. This calls OpenSky once and uploads one blob:

```powershell
Invoke-RestMethod -Method Post -Uri "http://localhost:7071/admin/functions/ingest_opensky_states" -ContentType "application/json" -Body "{}"
az storage blob list --account-name stskysafedev --container-name raw-aircraft --auth-mode login --query "[].name" -o tsv
```

The confirmed blob from the local integration test is `states_20261114T005615733086Z.json`.

### Settings

| Setting | Purpose |
| --- | --- |
| `OPENSKY_SCHEDULE` | Timer NCRONTAB. Initial value runs once every 10 minutes. |
| `AZURE_STORAGE_ACCOUNT_NAME` | Data account `stskysafedev`. Not a key. |
| `AZURE_RAW_CONTAINER` | `raw-aircraft`. |
| `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET` | Optional OAuth client. Set both or neither. |
| `OPENSKY_LAMIN`, `OPENSKY_LOMIN`, `OPENSKY_LAMAX`, `OPENSKY_LOMAX` | Bounding box. Defaults are Palm Beach County. |
| `OPENSKY_TIMEOUT`, `OPENSKY_MAX_RETRIES`, `OPENSKY_MAX_RETRY_WAIT` | Same limits as the local client. |
| `AzureWebJobsStorage` | Host storage. Local value `UseDevelopmentStorage=true` uses Azurite. Do not replace the Azure app's existing host setting with the raw-aircraft container. |
| `FUNCTIONS_WORKER_RUNTIME` | `python`. |

### Troubleshooting

- `No module named azure` or `No module named dotenv`: the host is not using `azure_functions\.venv`. Activate that environment, confirm `local.settings.json` contains `defaultExecutablePath` for `.venv\Scripts\python.exe`, and install `azure_functions\requirements.txt` there. Do not install those packages into the repository-root `.venv`.
- `azurite` is not recognized: run `npm install -g azurite`, then start it. `func start` still fails if Azurite is not running, because `AzureWebJobsStorage` points at local development storage.
- Port 7071 is already in use: stop the other Functions host, or start this one with `func start --port 7072` and change 7071 in the manual trigger URL to the same port.
- Import error for `ingestion.opensky_client` during a local run: start the host from the repository so `../src` exists. Before publish, run `stage_package.ps1`.
- OpenSky 401 or 403: set both client id and secret, or clear both for anonymous access.
- OpenSky 429 with a long retry time: daily credits are exhausted. The run stops on purpose.
- Blob upload 403 on your computer: run `az login` again. The function does not use an account key.
- Blob upload 403 for `aircraft.parquet`: the managed identity needs Storage Blob Data Contributor on `processed-aircraft`. The `raw-aircraft` role is already assigned.

### Cloud deployment status and next steps

The Function App `func-skysafe-rrajimon` is already running ingestion on Linux Flex Consumption, 512 MB, Canada Central. Its schedule is `0 */30 * * * *`, about 48 short runs per day. Leave that setting in place. Processing has not been published.

The next publish, when you approve it, adds `process_aircraft_snapshots` to the same app. It does not create another Function App or storage account. Set `PROCESSING_SCHEDULE` and `AZURE_PROCESSED_CONTAINER`, and grant the managed identity access to `processed-aircraft`, before that publish. A timer whose schedule setting is missing can prevent the host from indexing the ingestion function too.

Flex Consumption bills for executions and memory time. Adding one processing run per hour keeps the workload small, and it is not free. Use the existing app's Monitor page and cost analysis. Do not add another Application Insights resource unless you decide you need it.

Before publishing, confirm the subscription, the Function App, Python 3.10, 3.11, or 3.12 on the app, the managed identity, and the app settings:

```powershell
az account show --query "{name:name, id:id}" -o table
az functionapp show --resource-group rg-skysafe-dev --name func-skysafe-rrajimon --query "{state:state, os:kind, python:siteConfig.linuxFxVersion}" -o json
az functionapp identity show --resource-group rg-skysafe-dev --name func-skysafe-rrajimon
az functionapp config appsettings list --resource-group rg-skysafe-dev --name func-skysafe-rrajimon --query "[].name" -o tsv
```

The system-assigned identity already has **Storage Blob Data Contributor** on `raw-aircraft`. Before publishing processing, grant the same role on `processed-aircraft`. Replace `<principal-id>` and `<subscription-id>` with the values from the commands above.

```powershell
az role assignment create --assignee <principal-id> --role "Storage Blob Data Contributor" --scope "/subscriptions/<subscription-id>/resourceGroups/rg-skysafe-dev/providers/Microsoft.Storage/storageAccounts/stskysafedev/blobServices/default/containers/processed-aircraft"
```

Role assignment can take a few minutes to apply. Add the processing settings without removing `AzureWebJobsStorage`, `OPENSKY_SCHEDULE`, or the raw-container settings:

```powershell
az functionapp config appsettings set --resource-group rg-skysafe-dev --name func-skysafe-rrajimon --settings PROCESSING_SCHEDULE="0 10 * * * *" AZURE_PROCESSED_CONTAINER=processed-aircraft
```

Set the OpenSky client id and secret in the Portal, or with `az functionapp config appsettings set`, when you want authenticated calls. Leave both unset for anonymous access.

Stage the shared modules, then publish from `azure_functions`:

```powershell
cd azure_functions
.\stage_package.ps1
func azure functionapp publish func-skysafe-rrajimon --build remote
```

`--build remote` installs `azure_functions/requirements.txt` on Linux, including Pandas and PyArrow. The Linux runtime must be Python 3.10, 3.11, or 3.12 because of `azure-functions==1.26.0`. The staged package includes `vendor\src\ingestion\opensky_client.py` and `vendor\src\processing\aircraft_processor.py`. After a future processing publish, confirm the Parquet blob with the command in the processing section. Ingestion blobs remain:

```powershell
az storage blob list --account-name stskysafedev --container-name raw-aircraft --auth-mode login --query "[].name" -o tsv
```

## Azure Functions processing

`process_aircraft_snapshots` is a second timer in the same Function App. It does not call OpenSky. Once published, it will read every `states_*.json` blob from `raw-aircraft`, reuse `transform_aircraft_frame()` from `src/processing/aircraft_processor.py`, and write `processed-aircraft/aircraft.parquet`. The local command `python -m processing.aircraft_processor` still reads `data/raw` and writes `data/processed/aircraft.parquet`.

A full rebuild is practical for this prototype. The deployed ingestion schedule stores about 48 snapshots per day. A month is roughly 1,400 small JSON files, on the order of 15 MB, and the resulting table is tens of thousands of rows. That fits a 512 MB Flex Consumption instance. The job refuses the rebuild, and leaves the existing Parquet blob untouched, when it finds more than 2,000 snapshots or more than 64 MB of JSON. Those limits are `PROCESSING_MAX_SNAPSHOTS` and `PROCESSING_MAX_BYTES`. An incremental rebuild would be the next step only if the archive grows past that budget.

The rebuild downloads every snapshot, parses it, and builds the Parquet file in memory. The upload happens after that file is complete. A download error, a size-limit refusal, or an upload error does not replace `aircraft.parquet`. Malformed JSON is skipped and counted. Empty snapshots add no rows. If the valid rows are empty, the existing Parquet file is left as it is. A lease on `aircraft.processing.lock` stops a second run from writing at the same time. The lease lasts 60 seconds and is renewed while snapshots are still being read. If a run is interrupted, the lease expires and a later run can start. `host.json` allows a function to run for up to 10 minutes. Ingestion still finishes in a few seconds; the longer limit gives the rebuild time to download the saved JSON.

Rows without an ICAO24 are dropped. Observations are ordered by ICAO24 and position time before changes are calculated. Duplicate rows with the same ICAO24, position time, longitude, and latitude keep the first copy. The 60-second rule for `calculated_vertical_rate_fpm` is unchanged.

### Schedules

| Timer | Setting | Meaning |
| --- | --- | --- |
| `ingest_opensky_states` | `OPENSKY_SCHEDULE=0 */30 * * * *` | Second 0, every 30 minutes, UTC. This is the setting on the Function App. |
| `process_aircraft_snapshots` | `PROCESSING_SCHEDULE=0 10 * * * *` | Second 0, minute 10, every hour, UTC. Not published yet. |

A snapshot taken at 00:30 UTC is included in the 01:10 UTC rebuild. A snapshot taken at 01:00 UTC is included in that same rebuild.

### Run processing locally

The local processor does not need Azure:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m processing.aircraft_processor
```

The automated tests rebuild from fake snapshots and do not read or write Azure:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

### Settings and permissions

| Setting | Purpose |
| --- | --- |
| `AZURE_STORAGE_ACCOUNT_NAME` | `stskysafedev`. Already set for ingestion. |
| `AZURE_RAW_CONTAINER` | `raw-aircraft`. Already set. |
| `AZURE_PROCESSED_CONTAINER` | `processed-aircraft`. Add this before publishing the processor. |
| `PROCESSING_SCHEDULE` | `0 10 * * * *`. Add this before publishing. A missing schedule setting can stop the Function App from indexing `ingest_opensky_states` as well. |

The managed identity already has **Storage Blob Data Contributor** on `raw-aircraft`. Processing also needs **Storage Blob Data Contributor** on `processed-aircraft`, so it can write `aircraft.parquet` and the lock blob. Do not grant that role until you approve the cloud change. Host storage remains the separate account `rgskysafedev819c` through `AzureWebJobsStorage`. Do not point that setting at the aircraft containers.

`pandas==3.1.1` and `pyarrow==26.0.1` are in `azure_functions/requirements.txt`. Both provide Python 3.12 wheels. Install them in `azure_functions\.venv`, not in the repository-root environment when that environment is Python 3.13 or newer. `azure-functions==1.26.0` still requires Python 3.10, 3.11, or 3.12.

### Verify the processed blob after a future publish

```powershell
az storage blob list --account-name stskysafedev --container-name processed-aircraft --auth-mode login --query "[].{name:name, modified:properties.lastModified}" -o table
```

A successful run logs how many snapshots were read, how many malformed snapshots were skipped, and how many rows were written. The blob name is `aircraft.parquet`.

### Known limitations

Ingestion every 30 minutes does not produce the one-minute history the vertical-rate rule expects. `calculated_vertical_rate_fpm` is present only when two positions for the same aircraft are more than 0 seconds apart and at most 60 seconds apart. Consecutive cloud snapshots are normally 30 minutes apart, so that column is usually empty. `altitude_change_ft` and `speed_change_knots` are still the difference between the two saved points. That difference is not a continuous flight, and it is not an anomaly score. Anomaly detection is not implemented. The dashboard still splits history charts at gaps longer than 30 minutes.

The processor rebuilds the whole table. It does not append one snapshot to the previous Parquet file. Two runs cannot write at once, but a run that exceeds the snapshot or byte budget leaves the previous file unchanged and reports a failed execution.

## Tests

The automated tests do not call the network. OpenSky HTTP responses and Azure Blob uploads are mocked. The last full run reported 72 passed. That result is separate from the local Functions host test and from the scheduled cloud ingestion run that wrote `states_20261114T013000044556Z.json`.

Windows (PowerShell), from the project root with the virtual environment active:

```powershell
python -m pytest
```

Linux and macOS:

```bash
pytest
```
