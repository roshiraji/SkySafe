"""Read the processed aircraft Parquet blob with Microsoft Entra ID.

Local development uses the Azure CLI session from ``az login``.
In Azure, ``DefaultAzureCredential`` can use a managed identity.
This module does not read storage account keys, connection strings, or SAS tokens.
"""

from __future__ import annotations

import io
import json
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
POINTER_BLOB_NAME = "current.json"


class AzureDataError(Exception):
    """A download or Parquet failure with a message safe to show in Streamlit."""

    def __init__(self, message: str, blob_name: str = PROCESSED_BLOB_NAME) -> None:
        super().__init__(message)
        self.message = message
        self.blob_name = blob_name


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
    """Download the committed dataset, or the legacy blob when no pointer exists."""

    content, modified, _resolved = download_committed_dataset(
        service_client=service_client,
        account_name=account_name,
        container_name=container_name,
        blob_name=blob_name,
    )
    return content, modified


def download_committed_dataset(
    *,
    service_client: BlobServiceClient | None = None,
    account_name: str | None = None,
    container_name: str | None = None,
    blob_name: str = PROCESSED_BLOB_NAME,
) -> tuple[bytes, datetime, str]:
    """Resolve ``current.json`` and return Parquet bytes, modified time, and blob name.

    A missing pointer reads the legacy ``aircraft.parquet`` blob. ``bootstrap.json``
    is not a pointer and is not read. A pointer that exists but cannot be parsed,
    or a version blob that cannot be read, raises ``AzureDataError`` and does not
    read the legacy blob.
    """

    account, container = storage_settings()
    account = (account_name or account).strip()
    container = (container_name or container).strip()
    client = service_client if service_client is not None else _service_client(account)
    pointer = _download_named(client, account, container, POINTER_BLOB_NAME, missing_ok=True)
    if pointer is None:
        content, modified = _download_named(client, account, container, blob_name, missing_ok=False)
        return content, modified, blob_name
    try:
        document = json.loads(pointer[0])
        resolved = document["parquet_blob"]
        if not isinstance(resolved, str) or not resolved.strip():
            raise ValueError("parquet_blob is missing")
        if document.get("schema") != 1:
            raise ValueError("schema is missing")
    except (json.JSONDecodeError, UnicodeError, ValueError, TypeError, KeyError) as exc:
        raise AzureDataError(
            "current.json was found but is not a usable dataset pointer. "
            f"Legacy {blob_name} was not read.",
            blob_name=POINTER_BLOB_NAME,
        ) from exc
    try:
        content, modified = _download_named(client, account, container, resolved, missing_ok=False)
    except AzureDataError as exc:
        raise AzureDataError(
            f"Committed dataset {resolved} could not be read. Legacy {blob_name} was not read.",
            blob_name=resolved,
        ) from exc
    return content, modified, resolved


def _download_named(client, account: str, container: str, blob_name: str, *, missing_ok: bool):
    blob = client.get_blob_client(container=container, blob=blob_name)
    try:
        properties = blob.get_blob_properties()
        content = blob.download_blob().readall()
    except CredentialUnavailableError as exc:
        _log_failure(exc)
        raise AzureDataError(
            "Azure CLI credentials are unavailable or expired. "
            "Run az login in a terminal, then choose Refresh Data.",
            blob_name=blob_name,
        ) from exc
    except ClientAuthenticationError as exc:
        _log_failure(exc)
        raise AzureDataError(
            "Azure authentication failed. Run az login and use an account that can read Blob Storage.",
            blob_name=blob_name,
        ) from exc
    except ResourceNotFoundError as exc:
        code = _error_code(exc)
        # A missing current.json is the bootstrap state. The legacy blob is the
        # dataset until promotion, so this 404 is not a failed read.
        if missing_ok and code == "BlobNotFound":
            return None
        _log_failure(exc)
        if code == "ContainerNotFound":
            raise AzureDataError(
                f"Container {container} was not found in storage account {account}.",
                blob_name=blob_name,
            ) from exc
        raise AzureDataError(
            f"{blob_name} was not found in {account}/{container}.",
            blob_name=blob_name,
        ) from exc
    except HttpResponseError as exc:
        _log_failure(exc)
        if getattr(exc, "status_code", None) == 403:
            raise AzureDataError(
                f"Permission denied reading {container}. "
                "Storage Blob Data Reader on that container is required.",
                blob_name=blob_name,
            ) from exc
        status = getattr(exc, "status_code", None)
        raise AzureDataError(
            f"Could not download {blob_name} (HTTP {status or 'error'}).",
            blob_name=blob_name,
        ) from exc
    except ServiceRequestError as exc:
        _log_failure(exc)
        raise AzureDataError(
            f"Storage account {account} could not be reached. Check AZURE_STORAGE_ACCOUNT_NAME.",
            blob_name=blob_name,
        ) from exc
    return content, _as_utc(properties.last_modified)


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
    """Return the storage error code from a BlobNotFound-style response.

    ``get_blob_properties`` uses a request whose 404 body is empty, so
    ``exc.error`` is None. The SDK copies ``x-ms-error-code`` onto
    ``error_code`` after parsing that response. The header remains the source
    when that attribute was not set.
    """

    code = getattr(exc, "error_code", None)
    if code:
        return str(getattr(code, "value", code))
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        header = headers.get("x-ms-error-code")
        if header:
            return str(header)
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
