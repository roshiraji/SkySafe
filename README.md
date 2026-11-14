# SkySafe

SkySafe ingests aircraft state vectors from the [OpenSky Network](https://opensky-network.org/) REST API for a configurable geographic bounding box, cleans those snapshots, and displays the saved results. The default box is Palm Beach County, Florida.

Anomaly detection is not implemented. Processing converts units and calculates changes between saved observations. It does not label aircraft or predict outcomes.

## Layout

```
SkySafe/
├── src/
│   ├── ingestion/
│   │   └── opensky_client.py
│   └── processing/
│       └── aircraft_processor.py
├── data/
│   ├── raw/            # timestamped OpenSky JSON responses
│   └── processed/      # aircraft.parquet used by the dashboard
├── dashboard/
│   └── app.py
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

## Tests

The tests do not call the network. OpenSky HTTP responses are mocked.

Windows (PowerShell), from the project root with the virtual environment active:

```powershell
python -m pytest
```

Linux and macOS:

```bash
pytest
```
