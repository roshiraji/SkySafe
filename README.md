# SkySafe

SkySafe keeps a local history of aircraft state vectors over Palm Beach County, Florida, and a dashboard for reviewing that history. I started it after a local aviation accident, because I wanted a record of the aircraft that pass over the county and a way to look back at that record.

The collector uses the [OpenSky Network](https://opensky-network.org/) REST API. Azure Functions store each response and build a processed table once an hour. A Streamlit dashboard maps the saved positions and screens them with rules and two Isolation Forest models. A flag is an unusual saved row. SkySafe is not a real-time aviation safety system, and a score is not a probability of an emergency.

## Architecture

```mermaid
flowchart TB
  opensky[OpenSky Network]
  ingest[Function App ingest timer]
  raw[(Blob container raw-aircraft)]
  process[Function App processing timer]
  processed[(Blob container processed-aircraft)]
  registry[Container Registry]
  dashboard[Container App Streamlit]
  entra[Microsoft Entra ID]

  opensky -->|every 30 minutes| ingest
  ingest -->|unmodified JSON| raw
  raw -->|minute 10 each hour| process
  process -->|Parquet version and current.json| processed
  registry -->|private image with frozen models| dashboard
  processed -->|managed identity, read only| dashboard
  entra -->|sign-in required| dashboard
```

Ingestion and processing run in one Function App in Canada Central. The dashboard is a separate Container App. Its image contains the frozen models and does not contain the dataset or any credentials. The dashboard reads only the `processed-aircraft` container.

### Schedules

Both timers use UTC. Starting the host does not call OpenSky or rebuild the table.

| Timer | Cron expression | What it does |
| --- | --- | --- |
| `ingest_opensky_states` | `0 */30 * * * *` | At second 0, every 30 minutes. One OpenSky request for the county box, saved as JSON. That is about 48 requests per day. |
| `process_aircraft_snapshots` | `0 10 * * * *` | At second 0 of minute 10, every hour. Applies raw snapshots that are new or changed and publishes a Parquet version plus `current.json`. This timer does not call OpenSky. |

A snapshot taken at 00:30 UTC is available to the 01:10 UTC processing run. A snapshot taken at 01:00 UTC joins that same run when it fits the run's snapshot budget. Anything left over waits for the next hour. The county box is smaller than one square degree, so each state-vector request costs one OpenSky credit.

The local Functions example uses a 10-minute ingest timer for development. The deployed app stays on the 30-minute schedule above. Per-run limits, the manifest, and the benchmark are in [`docs/incremental_processing.md`](docs/incremental_processing.md).

## Production data

Checked on 16 December 2026. `current.json` named version `20261216T221010228320Z-128d9d53`.

| Item | Value |
| --- | ---: |
| Observations | 23,130 |
| Aircraft | 7,575 |
| Committed snapshots | 1,580 |
| Automated tests | 153 passing |

The legacy `aircraft.parquet` blob was left in place. `bootstrap.json` was not present.

## Anomaly results

The models were fit on 15 December 2026 and were not retrained on the 16 December table. Eligible airborne rows were split by snapshot time, about 70% train, 15% validation, and 15% test. The operating cutoff is the most unusual 1% of validation scores, stored before any test flag was counted. The displayed score is the negative of `decision_function` after a scaler fit on the training rows only. A higher score is more unusual.

Held-out window: 2026-12-10 22:59:58 UTC through 2026-12-15 12:59:42 UTC. Eligible test rows: 2,743.

| Model | Features | Frozen cutoff | Test flags |
| --- | --- | ---: | ---: |
| A, measurement | altitude, speed, vertical rate | 0.12756239362247127 | 26 / 2,743 (0.948%) |
| B, contextual | Model A, plus latitude, longitude, and position age | 0.09181095356281012 | 18 / 2,743 (0.656%) |

There are no verified anomaly labels, so this project does not report accuracy, precision, recall, or F1. On that same file the rules produced 193 flags, 184 of them for a position older than 300 seconds. The method, rule definitions, overlap counts, and reviewed callsigns are in [`docs/anomaly_evaluation.md`](docs/anomaly_evaluation.md).

The dashboard's first metric row scores the whole loaded table with these frozen cutoffs. Its held-out row counts observations inside the saved time window. Rows added by later processing can change that count. Those newer rows were not part of the 2,743 test rows above.

## Dashboard

The page has four tabs: Overview, Aircraft History, Anomaly Analysis, and Data Explorer. Overview can show the latest snapshot, a density count, or the newest saved position per aircraft in a date range. History charts break a track when the gap is longer than 30 minutes. Times display in Eastern Time by default, with a UTC option. The page reads saved data. It does not call OpenSky.

No dashboard screenshots are stored in this repository. The evaluation plots under `reports/anomaly/` stay on the machine that trained the models.

The hosted app is [app-skysafe-dashboard](https://app-skysafe-dashboard.delightfulbeach-ded6872f.canadacentral.azurecontainerapps.io/). The container revision is healthy. Anonymous requests are sent to Microsoft Entra sign-in and do not receive aircraft data. Signed-in verification awaits FAU administrator consent. Resource names, probes, and the deployment record are in [`docs/dashboard_container.md`](docs/dashboard_container.md).

## Limitations

- The archive is a 30-minute sample. A maneuver that begins and ends between snapshots is absent. Successive rows for one aircraft are often different passes.
- `calculated_vertical_rate_fpm` is stored only when two positions for the same aircraft are at most 60 seconds apart. With a 30-minute collector, that column is usually empty. The models do not invent a rate across the gap.
- A high score or a rule flag can be ordinary jet cruise in this county mix, a strong tailwind, a stale position, or a bad altitude on a ground report.
- Model B includes latitude, longitude, and position age, so it can rank a row whose altitude and speed are ordinary.
- Each processing run still reads and rewrites one Parquet file. The current version and the previous version are kept.
- The hosted dashboard has not been checked in a signed-in browser. That check waits on FAU administrator consent.

## Future work

- Record a validation result for a malformed raw snapshot, so later runs do not keep retrying it.
- Store the processed table as partitioned Parquet, so an hourly run does not rewrite the whole file.
- Train a new model only as a separate, documented experiment. The cutoffs above stay the December 15 result until that happens.

## Local setup

Python 3.11 or newer is enough for the dashboard and the tests. The Function App package uses a separate Python 3.12 environment. That setup, Azurite, and the manual trigger are in [`docs/local_development.md`](docs/local_development.md).

`data/processed/aircraft.parquet` and `models/anomaly/*.joblib` are not in Git. `.env` is not in Git. Without the Parquet file, the local page has no table. Without the model files, Anomaly Analysis still runs the rule screens and says the model is unavailable. Copy the trained files onto the machine that should score rows. `scripts/train_anomaly_models.py` fits a new pair of models and replaces those local files. It is optional, and it was not run for the results above.

Windows (PowerShell):

```powershell
git clone https://github.com/roshiraji/SkySafe.git
cd SkySafe
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Linux and macOS:

```bash
git clone https://github.com/roshiraji/SkySafe.git
cd SkySafe
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501. The sidebar defaults to Local Parquet and Eastern Time. Stop the server with Ctrl+C.

Create an OpenSky API client only if you want authenticated calls, and put the id and secret in `.env`. Leave both empty for anonymous access. Anonymous access has a smaller daily credit bucket.

Run the tests from the repository root. They mock OpenSky and Blob Storage.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Where the detail lives

| Topic | Document |
| --- | --- |
| December 15 model experiment | [`docs/anomaly_evaluation.md`](docs/anomaly_evaluation.md) |
| Incremental processing, benchmark, and publish procedure | [`docs/incremental_processing.md`](docs/incremental_processing.md) |
| Container Apps deployment | [`docs/dashboard_container.md`](docs/dashboard_container.md) |
| Local ingest, processing, Functions host, and troubleshooting | [`docs/local_development.md`](docs/local_development.md) |
