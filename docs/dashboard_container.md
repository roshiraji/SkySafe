# SkySafe dashboard container

Deployed on 16 December 2026 to the Azure for Students subscription, in Canada Central, inside the existing resource group `rg-skysafe-dev`. Ingestion, processing, model files, and storage blobs were not changed. Do not run the create commands in this page again. Those resources already exist.

The hosted page is https://app-skysafe-dashboard.delightfulbeach-ded6872f.canadacentral.azurecontainerapps.io/

A browser request redirects to Microsoft Entra sign-in. Only `rrajimon2025@fau.edu`, which has the Dashboard user role, is assigned. Anonymous requests receive 401, or 302 to the sign-in page, and do not receive aircraft data. The signed-in dashboard has not been clicked through yet.

| Setting | Actual value |
| --- | --- |
| Registry | `acrskysafedev.azurecr.io`, Basic, admin disabled, anonymous pull disabled |
| Image | `skysafe-dashboard@sha256:c60f793a5c02848bb59f4888ddead7dd17cdd0c7f3166b2049ee3c2a06694697` |
| Tag | `phase6b-c60f793a5c02` |
| Environment | `env-skysafe-dev`, Consumption only, no Dedicated profile |
| Logs | `workspace-rgskysafedevTYX4`, PerGB2018, 30-day retention |
| App | `app-skysafe-dashboard`, revision `app-skysafe-dashboard--0000002` |
| Size | 0.5 vCPU, 1 GiB, minimum 0 replicas, maximum 1 |
| Port | 8501, external HTTPS, insecure HTTP redirected |
| Pull identity | user-assigned `id-skysafe-dashboard-pull`, AcrPull on the registry only |
| Data identity | system-assigned principal `ffc251d9-3ac0-4029-a6cb-e8ba72c0848f`, Storage Blob Data Reader on `processed-aircraft` only |
| Entra app | `SkySafe Dashboard`, client `c03f6280-5bd4-43a1-b34d-4c04e45c64e8`, assignment required |

The image tag built on this machine is `skysafe-dashboard:local`. The container listens on port 8501. A local check maps that port to host port 8502 so it does not take the existing dashboard on port 8501.

## What the image contains

The image is `python:3.14.6-slim-bookworm`. That matches the local loader, which reads the 15 December 2026 Isolation Forest artifacts with joblib 1.6.0, NumPy 2.5.4, and scikit-learn 1.8.0. The Azure Functions app remains on Python 3.12 and is not copied into this image.

`requirements-dashboard.txt` uses the same pins as `requirements.txt` for the packages the page imports. pytest and matplotlib are omitted because the running page does not import them.

Copied into the image:

- `dashboard/` — Overview, Aircraft History, Anomaly Analysis, Data Explorer, Eastern Time and UTC display
- `src/ingestion/opensky_client.py` — bounding-box defaults only; the page does not call OpenSky
- `src/analysis/` — rule screens and the Isolation Forest loader
- `models/anomaly/measurement.joblib`, `contextual.joblib`, and both metadata files

Frozen cutoffs stay in those metadata files: Model A `0.12756239362247127`, Model B `0.09181095356281012`. The image does not retrain them.

Left out by `.dockerignore`: `.git`, `.venv`, `.env`, raw and processed datasets, `azure_functions/`, tests, reports, scripts, and markdown. No storage key, connection string, or client secret is written into the Dockerfile.

## Authentication

Local `streamlit run dashboard/app.py` is unchanged. `DefaultAzureCredential` still uses the Azure CLI session from `az login` when Azure mode is selected, and the default source remains the local Parquet file unless `SKYSAFE_DATA_SOURCE=azure`.

The image sets `SKYSAFE_DATA_SOURCE=azure`, `AZURE_STORAGE_ACCOUNT_NAME=stskysafedev`, and `AZURE_PROCESSED_CONTAINER=processed-aircraft`. Those values are account and container names, not secrets. Pointer behavior is the same code as the local Azure mode:

- `current.json` names the committed Parquet blob.
- A missing `current.json` reads the legacy blob `aircraft.parquet`.
- `bootstrap.json` is not a dataset pointer and is not read.
- A pointer that exists but cannot be parsed, or a version blob that cannot be read, raises an error and does not open the legacy blob.

The hosted app sets `AZURE_TOKEN_CREDENTIALS=prod`. azure-identity 1.27 then uses only environment, workload-identity, and managed-identity credentials. No `AZURE_CLIENT_ID` is set, so the token request uses the system-assigned identity rather than the user-assigned pull identity. A token taken inside the running container had object id `ffc251d9-3ac0-4029-a6cb-e8ba72c0848f`, which is that system identity. The app does not use a storage account key. That identity has **Storage Blob Data Reader** on the `processed-aircraft` container only.

### Local container test without putting secrets in the image

The published image does not contain the Azure CLI. A Linux container cannot run the Windows `az` executable, so mounting `%USERPROFILE%\.azure` does not sign the container in.

For a local blob check, pass a credential only for that process. Do not add it to the Dockerfile, do not commit it, and do not use `--env-file` with a file that is stored in the repo:

```powershell
docker run --rm -p 8502:8501 `
  -e AZURE_TOKEN_CREDENTIALS=prod `
  -e AZURE_TENANT_ID `
  -e AZURE_CLIENT_ID `
  -e AZURE_CLIENT_SECRET `
  skysafe-dashboard:local
```

Set those three variables in the PowerShell session first, from a credential you already manage outside the repository. `AZURE_TOKEN_CREDENTIALS=prod` keeps the chain on that environment credential and does not start an interactive login. Omit the secret variables when the container is only being checked with a mounted local Parquet file.

The UI check that does not need Azure mounts the local processed file read-only and overrides the source:

```powershell
docker run --rm -p 8502:8501 `
  -e SKYSAFE_DATA_SOURCE=local `
  -v "${PWD}\data\processed\aircraft.parquet:/app/data/processed/aircraft.parquet:ro" `
  skysafe-dashboard:local
```

That mount is for the local check. The processed file is not copied into the image.

## Measured local run

Checked on 16 December 2026 with `skysafe-dashboard:local` on host port 8502 and the read-only local Parquet mount. The image reports 1.14 GB. Streamlit answered `/_stcore/health` about 5 seconds after the container started. After both models and the page were loaded, the process used about 243 MiB and under 1% CPU. That measurement is the 279-row local file, not the 22,670-row processed blob. 0.5 vCPU and 1 GiB still leave room for the larger table. The same synthetic airborne probe scored 0.04830874508951588 on Model A and 0.04970697202375929 on Model B, with the frozen cutoffs unchanged.

No Azure credential was passed into that container, and none was created. Blob reads from the container were not part of this check. The host dashboard already reads the processed container with `az login`.

## Proposed Azure resources

| Setting | Value |
| --- | --- |
| Resource group | `rg-skysafe-dev` (existing) |
| Region | Canada Central |
| Container Registry | private Basic registry; name must be globally unique, for example `acrskysafedev` |
| Environment | `env-skysafe-dev` |
| Container app | `app-skysafe-dashboard` |
| Workload | Consumption |
| CPU | 0.5 vCPU to start |
| Memory | 1 GiB to start |
| Replicas | minimum 0, maximum 1 |
| Target port | 8501 |
| Ingress | external HTTPS, insecure HTTP disabled |
| Data identity | system-assigned, Storage Blob Data Reader on `stskysafedev/processed-aircraft` |
| Registry pull | user-assigned `id-skysafe-dashboard-pull`, AcrPull, admin user disabled |

Replace `acrskysafedev` if that name is already taken. Do not enable the registry admin user and do not allow anonymous image pulls.

## Commands

These commands are the record of the 16 December 2026 deployment. They have already been run. Running them again attempts to create the same resources. They did not change the Function App, its timers, or any blob.

### 1. Private registry

```powershell
az acr create `
  --resource-group rg-skysafe-dev `
  --name acrskysafedev `
  --sku Basic `
  --admin-enabled false `
  --public-network-enabled true `
  --location canadacentral
```

`public-network-enabled` lets the Container App pull the image over Azure's public endpoint. Anonymous docker pull still fails because the repository is private. Admin credentials stay off.

### 2. Tag and push

```powershell
az acr login --name acrskysafedev
docker tag skysafe-dashboard:local acrskysafedev.azurecr.io/skysafe-dashboard:phase6
docker push acrskysafedev.azurecr.io/skysafe-dashboard:phase6
```

`az acr login` uses the current Azure CLI user. It does not write a registry password into the image.

### 3. Container Apps environment

```powershell
az containerapp env create `
  --resource-group rg-skysafe-dev `
  --name env-skysafe-dev `
  --location canadacentral
```

This command also creates a Log Analytics workspace. Record that workspace name. Deleting the environment does not delete the workspace.

### 4. Container App and system identity

Create the app after the image is in the registry. The first revision may fail to pull until step 5 finishes and the role assignment propagates.

```powershell
az containerapp create `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --environment env-skysafe-dev `
  --image acrskysafedev.azurecr.io/skysafe-dashboard:phase6 `
  --ingress external `
  --target-port 8501 `
  --transport auto `
  --cpu 0.5 `
  --memory 1.0Gi `
  --min-replicas 0 `
  --max-replicas 1 `
  --system-assigned
```

### 5. Registry pull for the system identity

```powershell
$principalId = az containerapp identity show `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --query principalId `
  --output tsv
$registryId = az acr show `
  --resource-group rg-skysafe-dev `
  --name acrskysafedev `
  --query id `
  --output tsv
az role assignment create `
  --assignee-object-id $principalId `
  --assignee-principal-type ServicePrincipal `
  --role AcrPull `
  --scope $registryId
az containerapp registry set `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --server acrskysafedev.azurecr.io `
  --identity system
```

Wait a few minutes if the pull still returns 403. Role assignment is not instant.

### 6. Storage Blob Data Reader on the processed container

```powershell
$subscriptionId = az account show --query id --output tsv
$containerScope = "/subscriptions/$subscriptionId/resourceGroups/rg-skysafe-dev/providers/Microsoft.Storage/storageAccounts/stskysafedev/blobServices/default/containers/processed-aircraft"
az role assignment create `
  --assignee-object-id $principalId `
  --assignee-principal-type ServicePrincipal `
  --role "Storage Blob Data Reader" `
  --scope $containerScope
```

The scope is the `processed-aircraft` container. Do not grant this identity access to `raw-aircraft`, and do not grant Storage Blob Data Contributor.

### 7. Application environment variables

```powershell
az containerapp update `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --set-env-vars `
    SKYSAFE_DATA_SOURCE=azure `
    AZURE_STORAGE_ACCOUNT_NAME=stskysafedev `
    AZURE_PROCESSED_CONTAINER=processed-aircraft `
    AZURE_TOKEN_CREDENTIALS=prod
```

Do not set `AZURE_CLIENT_SECRET`, a storage connection string, or an account key.

### 8. HTTPS ingress and sign-in

Ingress from step 4 is external and uses HTTPS. Reject HTTP:

```powershell
az containerapp ingress update `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --target-port 8501 `
  --transport auto `
  --type external `
  --allow-insecure false
```

Anonymous public access is not the intended configuration. Register an Entra application whose redirect URI is `https://<container-app-fqdn>/.auth/login/aad/callback`. Store the client secret as a Container App secret, then point authentication at that secret name:

```powershell
az containerapp secret set `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --secrets microsoft-provider-authentication-secret=<client-secret>
az containerapp auth microsoft update `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --client-id <application-id> `
  --tenant-id <tenant-id> `
  --client-secret-setting-name microsoft-provider-authentication-secret `
  --yes
az containerapp auth update `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --enabled true `
  --unauthenticated-client-action RedirectToLoginPage
```

Replace the angle-bracket values. Do not commit the client secret. The secret lives in the Container App, not in the image.

### 9. Check the hosted page

```powershell
$fqdn = az containerapp show `
  --resource-group rg-skysafe-dev `
  --name app-skysafe-dashboard `
  --query properties.configuration.ingress.fqdn `
  --output tsv
curl.exe "https://$fqdn/_stcore/health"
```

A browser request is redirected to Entra before Streamlit runs, so `curl` without a sign-in cookie receives 302 or 401 rather than `ok`. After sign-in, the sidebar should show Azure Blob Storage and the committed blob named by `current.json`. On 16 December 2026 that blob was `versions/20261216T221010228320Z-128d9d53/aircraft.parquet`, with 23,130 observations and 7,575 aircraft. `bootstrap.json` is not present and is not a dataset pointer.

### 10. Cost review and cleanup of hosting resources only

List prices before leaving the resources running:

```powershell
az consumption budget list --resource-group rg-skysafe-dev
```

If the hosted dashboard should be removed, delete only the resources created for this host. Delete the role assignments before the identities. Do not delete the Function App identity's existing Storage Blob Data Contributor assignment.

```powershell
az role assignment delete --assignee ffc251d9-3ac0-4029-a6cb-e8ba72c0848f --role "Storage Blob Data Reader" --scope /subscriptions/c1c601c6-f736-40a1-a788-d040c2e96489/resourceGroups/rg-skysafe-dev/providers/Microsoft.Storage/storageAccounts/stskysafedev/blobServices/default/containers/processed-aircraft
az role assignment delete --assignee f4e076a4-ffbf-47b8-bab8-08c1dec82734 --role AcrPull --scope /subscriptions/c1c601c6-f736-40a1-a788-d040c2e96489/resourceGroups/rg-skysafe-dev/providers/Microsoft.ContainerRegistry/registries/acrskysafedev
az containerapp delete --resource-group rg-skysafe-dev --name app-skysafe-dashboard --yes
az containerapp env delete --resource-group rg-skysafe-dev --name env-skysafe-dev --yes
az identity delete --resource-group rg-skysafe-dev --name id-skysafe-dashboard-pull
az monitor log-analytics workspace delete --resource-group rg-skysafe-dev --workspace-name workspace-rgskysafedevTYX4 --yes --force
az acr delete --resource-group rg-skysafe-dev --name acrskysafedev --yes
az ad app delete --id c03f6280-5bd4-43a1-b34d-4c04e45c64e8
```

Do not delete `rg-skysafe-dev`, `stskysafedev`, `func-skysafe-rrajimon`, `current.json`, or `aircraft.parquet`.

## Cost

Prices below are USD list prices for Canada Central from the Azure Retail Prices API around 14–16 December 2026. An enterprise agreement can differ. Check the pricing page again before creating resources.

| Meter | List price | What this design does |
| --- | --- | --- |
| Container Apps active vCPU | $0.000034 per vCPU-second after the free grant | 0.5 vCPU while a replica is running |
| Container Apps active memory | $0.000004 per GiB-second after the free grant | 1 GiB while a replica is running |
| Container Apps requests | $0.40 per million after 2 million free requests | one personal dashboard stays inside the free request grant |
| Free grant, per subscription per month | 180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests | about 100 hours of this 0.5 vCPU / 1 GiB shape |
| Scale to zero | no compute charge at 0 replicas | minimum replicas is 0 |
| Always on | about $48 per month for this shape before requests | 0.5 vCPU and 1 GiB for 730 hours, after the free grant |
| Container Registry Basic | about $0.167 per day, about $5 per month | charged while the registry exists; 10 GiB included |
| Registry storage above 10 GiB | $0.10 per GB-month | this image should stay inside the included 10 GiB |
| Log Analytics ingestion | first 5 GB per month free, then about $2.76 per GB | the environment creates a workspace even when the app is scaled to zero |

A registry plus light use that stays inside the Container Apps free grant is about $5 per month, plus any logs past 5 GB. Leaving one replica running all month is about $53 before logs. A Dedicated workload profile is several hundred dollars per month and is not the proposed plan.

Cost-saving choices already in this design: Consumption instead of Dedicated, minimum replicas 0, maximum replicas 1, Basic registry, and no registry admin user. Scale to zero has a cold start. If that cold start is unacceptable later, a minimum of 1 replica adds idle compute and should be a separate decision.

## Restrictions that can block the first create

- The registry name must be globally unique.
- Creating the app and assigning roles needs permission to write in `rg-skysafe-dev` and to assign roles on the registry and the storage container.
- AcrPull can take several minutes to take effect. The first revision can fail until then.
- `AZURE_TOKEN_CREDENTIALS=prod` will not succeed until the storage role assignment has propagated.
- Entra authentication needs an app registration and a redirect URI. Until that is enabled, external ingress would be reachable without a sign-in prompt. Do not treat that as the finished configuration.
- The container starts without a local Parquet file. The first hosted page load depends on blob read access.
