"""Read the processed aircraft Parquet blob with Microsoft Entra ID.

Local development uses the Azure CLI session from ``az login``.
In Azure, ``DefaultAzureCredential`` can use a managed identity.
This module does not read storage account keys, connection strings, or SAS tokens.
"""

from __future__ import annotations

import io
import logging
import os
from datetime import datetime, timezone

import pandas as pd
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
    ServiceRequestError,
)
from azure.identity import CredentialUnavailableError, DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

logger = logging.getLogger("skysafe.dashboard")

DEFAULT_ACCOUNT_NAME = "stskysafedev"
DEFAULT_CONTAINER_NAME = "processed-aircraft"
PROCESSED_BLOB_NAME = "aircraft.parquet"


class AzureDataError(Exception):
    """A download or Parquet failure with a message safe to show in Streamlit."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def storage_settings() -> tuple[str, str]:
    """Return the account and processed container, with development defaults."""

    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:
        pass
    account = os.getenv("AZURE_STORAGE_ACCOUNT_NAME", "").strip() or DEFAULT_ACCOUNT_NAME
    container = os.getenv("AZURE_PROCESSED_CONTAINER", "").strip() or DEFAULT_CONTAINER_NAME
    return account, container


def download_aircraft_parquet(
    *,
    service_client: BlobServiceClient | None = None,
    account_name: str | None = None,
    container_name: str | None = None,
    blob_name: str = PROCESSED_BLOB_NAME,
) -> tuple[bytes, datetime]:
    """Download ``aircraft.parquet`` and return its bytes and UTC last-modified time."""

    account, container = storage_settings()
    account = (account_name or account).strip()
    container = (container_name or container).strip()
    client = service_client if service_client is not None else _service_client(account)
    blob = client.get_blob_client(container=container, blob=blob_name)
    try:
        properties = blob.get_blob_properties()
        content = blob.download_blob().readall()
    except CredentialUnavailableError as exc:
        _log_failure(exc)
        raise AzureDataError(
            "Azure CLI credentials are unavailable or expired. "
            "Run az login in a terminal, then choose Refresh Data."
        ) from exc
    except ClientAuthenticationError as exc:
        _log_failure(exc)
        raise AzureDataError(
            "Azure authentication failed. Run az login and use an account that can read Blob Storage."
        ) from exc
    except ResourceNotFoundError as exc:
        _log_failure(exc)
        code = _error_code(exc)
        if code == "ContainerNotFound":
            raise AzureDataError(
                f"Container {container} was not found in storage account {account}."
            ) from exc
        raise AzureDataError(f"{blob_name} was not found in {account}/{container}.") from exc
    except HttpResponseError as exc:
        _log_failure(exc)
        if getattr(exc, "status_code", None) == 403:
            raise AzureDataError(
                f"Permission denied reading {container}. "
                "Storage Blob Data Reader on that container is required."
            ) from exc
        status = getattr(exc, "status_code", None)
        raise AzureDataError(
            f"Could not download {blob_name} (HTTP {status or 'error'})."
        ) from exc
    except ServiceRequestError as exc:
        _log_failure(exc)
        raise AzureDataError(
            f"Storage account {account} could not be reached. Check AZURE_STORAGE_ACCOUNT_NAME."
        ) from exc
    modified = _as_utc(properties.last_modified)
    return content, modified


def read_parquet_bytes(content: bytes) -> pd.DataFrame:
    """Parse Parquet bytes. An empty table is returned, not treated as a download failure."""

    if not content:
        raise AzureDataError("aircraft.parquet is empty and is not a valid Parquet file.")
    try:
        frame = pd.read_parquet(io.BytesIO(content), engine="pyarrow")
    except Exception as exc:
        logger.warning("Processed Parquet parse failed (%s).", type(exc).__name__)
        raise AzureDataError(
            "aircraft.parquet was downloaded but is not a readable Parquet file."
        ) from exc
    if not isinstance(frame, pd.DataFrame):
        raise AzureDataError("aircraft.parquet did not contain a table.")
    return frame


def _service_client(account_name: str) -> BlobServiceClient:
    return BlobServiceClient(
        account_url=f"https://{account_name}.blob.core.windows.net",
        credential=DefaultAzureCredential(exclude_interactive_browser_credential=True),
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _error_code(exc: HttpResponseError) -> str:
    code = getattr(exc, "error_code", None)
    if code:
        return str(code)
    error = getattr(exc, "error", None)
    nested = getattr(error, "code", None)
    return str(nested or "")


def _log_failure(exc: Exception) -> None:
    logger.warning(
        "Azure processed-data read failed (%s, status=%s, code=%s).",
        type(exc).__name__,
        getattr(exc, "status_code", None),
        _error_code(exc) if isinstance(exc, HttpResponseError) else "",
    )
