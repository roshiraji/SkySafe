# SkySafe

SkySafe ingests aircraft state vectors from the [OpenSky Network](https://opensky-network.org/) REST API for a configurable geographic bounding box, cleans those snapshots, and displays the saved results. The default box is Palm Beach County, Florida. A separate Azure Functions app can upload those raw snapshots to Blob Storage on a timer. That app has been tested on a local Functions host. It has not been published, so the Function App in Azure is not running the schedule.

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
├── azure_functions/     # timer trigger; tested locally, not published
│   ├── function_app.py
│   ├── ingest_job.py
│   ├── blob_upload.py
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

The dashboard reads `data/processed/aircraft.parquet`. It shows how many aircraft and observations were saved, the age of the newest observation, the latest known position of each aircraft, and altitude and ground-speed history for the aircraft selected in the dropdown. The map is centered at latitude 26.7, longitude -80.2 so Palm Beach County fills the view. Markers and charts are saved observations, not a live track. Hover a marker for callsign, ICAO24, altitude, and ground speed. History charts mark each saved observation and keep a gap longer than 30 minutes from being drawn as one continuous flight. Anomaly detection is not implemented.

The page does not call OpenSky. A collapsed section still shows the newest raw JSON snapshot.

Windows (PowerShell), from the project root. Use this when the virtual environment is already active:

```powershell
streamlit run dashboard/app.py
```

The same launch works in a new PowerShell window without activating the environment first:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Streamlit opens the page at http://localhost:8501. Stop it with Ctrl+C. If the Parquet file is missing or empty, the page explains how to build it instead of failing.

Linux and macOS, from the project root with the virtual environment active:

```bash
streamlit run dashboard/app.py
```

## Azure Functions ingestion

The timer function is a separate program from the Streamlit dashboard. After publication it would call the same OpenSky client, keep the API JSON unchanged, and upload a new blob. It does not run anomaly detection, and this repository does not deploy the dashboard.

### What has been verified

Three different checks are easy to mix up:

| Check | Result |
| --- | --- |
| Automated tests | 58 pytest tests passed. OpenSky and Blob Storage are mocked. These tests do not call the network. |
| Local integration | Succeeded with Azure Functions Core Tools 4.16.0, the Python 3.12 virtual environment in `azure_functions/.venv`, and Azurite. A manual trigger of `ingest_opensky_states` retrieved 4 state vectors. Blob Storage returned HTTP 201 for `states_20261114T005615733086Z.json` in account `stskysafedev`, container `raw-aircraft`. Azure CLI listed that blob. |
| Cloud deployment | Has not happened. Resource group `rg-skysafe-dev`, storage account `stskysafedev`, containers `raw-aircraft` and `processed-aircraft`, and Function App `func-skysafe-rrajimon` exist in Canada Central. The Function App is not running this timer. |

### Architecture

```text
OPENSKY_SCHEDULE (NCRONTAB, UTC)
    -> ingest_opensky_states
    -> OpenSkyClient.fetch_states() for the Palm Beach County box
    -> original JSON, named states_YYYYMMDDTHHMMSSffffffZ.json
    -> Blob container raw-aircraft on stskysafedev
```

`function_app.py` registers one Python v2 timer trigger. The schedule is the app setting `OPENSKY_SCHEDULE`, initially `0 */10 * * * *`: second 0, every 10 minutes. `run_on_startup` is false, so starting the host does not call OpenSky. `ingest_job.py` performs one fetch and one upload. `blob_upload.py` writes the blob.

Azure publishes only the `azure_functions/` folder. Local `func start` imports `../src`. Before a publish, `stage_package.ps1` copies `src/ingestion/opensky_client.py` into `azure_functions/vendor/src`. That copy is gitignored and is what the cloud package imports. `.funcignore` keeps the local virtual environment, `local.settings.json`, and the staging script out of the package.

### OpenSky workflow

Each run uses `OpenSkyConfig.from_env()` and the Palm Beach bounding box (`OPENSKY_LAMIN` 26.32, `OPENSKY_LOMIN` -80.89, `OPENSKY_LAMAX` 26.99, `OPENSKY_LOMAX` -80.03). The area is under one square degree, so each `/states/all` call costs one OpenSky credit. A 10-minute schedule is about 144 requests per day.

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
- Blob upload 403 after a future Azure publish: the Function App identity does not have Storage Blob Data Contributor on `raw-aircraft`.

### Cloud deployment status and next steps

The Function App `func-skysafe-rrajimon` is already created (Linux, Flex Consumption, 512 MB, Canada Central). No function from this repository has been published to it, and Azure is not executing the 10-minute schedule.

Publish only when you choose to. These commands use the existing app. They do not create another Function App or storage account.

Flex Consumption bills for executions and memory time. A 10-minute timer is about 144 short runs per day at 512 MB. That is a small workload, and it is not free. Use the existing app's Monitor page and cost analysis. Do not add another Application Insights resource unless you decide you need it.

Before publishing, confirm the subscription, the Function App, Python 3.10, 3.11, or 3.12 on the app, the managed identity, and the app settings:

```powershell
az account show --query "{name:name, id:id}" -o table
az functionapp show --resource-group rg-skysafe-dev --name func-skysafe-rrajimon --query "{state:state, os:kind, python:siteConfig.linuxFxVersion}" -o json
az functionapp identity show --resource-group rg-skysafe-dev --name func-skysafe-rrajimon
az functionapp config appsettings list --resource-group rg-skysafe-dev --name func-skysafe-rrajimon --query "[].name" -o tsv
```

Enable the system-assigned managed identity if it is not already enabled, then grant **Storage Blob Data Contributor** on the `raw-aircraft` container only. Replace `<principal-id>` and `<subscription-id>` with the values from the commands above.

```powershell
az functionapp identity assign --resource-group rg-skysafe-dev --name func-skysafe-rrajimon
az role assignment create --assignee <principal-id> --role "Storage Blob Data Contributor" --scope "/subscriptions/<subscription-id>/resourceGroups/rg-skysafe-dev/providers/Microsoft.Storage/storageAccounts/stskysafedev/blobServices/default/containers/raw-aircraft"
```

Role assignment can take a few minutes to apply. Add the function settings without removing `AzureWebJobsStorage` or `AzureWebJobsStorage__accountName`:

```powershell
az functionapp config appsettings set --resource-group rg-skysafe-dev --name func-skysafe-rrajimon --settings OPENSKY_SCHEDULE="0 */10 * * * *" AZURE_STORAGE_ACCOUNT_NAME=stskysafedev AZURE_RAW_CONTAINER=raw-aircraft OPENSKY_TIMEOUT=15 OPENSKY_MAX_RETRIES=2 OPENSKY_MAX_RETRY_WAIT=5 OPENSKY_LAMIN=26.32 OPENSKY_LOMIN=-80.89 OPENSKY_LAMAX=26.99 OPENSKY_LOMAX=-80.03
```

Set the OpenSky client id and secret in the Portal, or with `az functionapp config appsettings set`, when you want authenticated calls. Leave both unset for anonymous access.

Stage the OpenSky client, then publish from `azure_functions`:

```powershell
cd azure_functions
.\stage_package.ps1
func azure functionapp publish func-skysafe-rrajimon --build remote
```

`--build remote` installs `azure_functions/requirements.txt` on Linux. The Linux runtime must be Python 3.10, 3.11, or 3.12 because of `azure-functions==1.26.0`. The staged `vendor\src\ingestion\opensky_client.py` is part of that package. After a future publish, confirm a new blob with:

```powershell
az storage blob list --account-name stskysafedev --container-name raw-aircraft --auth-mode login --query "[].name" -o tsv
```

## Tests

The automated tests do not call the network. OpenSky HTTP responses and Azure Blob uploads are mocked. The last full run reported 58 passed. That result is separate from the local Functions host test, which did call OpenSky and upload `states_20261114T005615733086Z.json`.

Windows (PowerShell), from the project root with the virtual environment active:

```powershell
python -m pytest
```

Linux and macOS:

```bash
pytest
```
