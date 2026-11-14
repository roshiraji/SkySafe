"""Read raw OpenSky snapshots and publish one processed Parquet blob.

Authentication uses DefaultAzureCredential:

- On a developer machine, Azure CLI credentials from ``az login`` are used.
- In the Function App, the system-assigned managed identity is used.

No storage account key or connection string is read by this module.
"""

from __future__ import annotations

import os
from typing import Any

from azure.core.exceptions import HttpResponseError, ResourceExistsError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings


class ProcessedStoreConfigError(RuntimeError):
    """Raised when the storage account or containers are not configured."""


class ProcessedDatasetStore:
    """Blob Storage access for one full rebuild of ``aircraft.parquet``."""

    OUTPUT_BLOB = "aircraft.parquet"
    LOCK_BLOB = "aircraft.processing.lock"

    def __init__(
        self,
        account_name: str,
        raw_container: str,
        processed_container: str,
        service_client: Any | None = None,
        credential: Any | None = None,
    ) -> None:
        if not account_name.strip():
            raise ProcessedStoreConfigError(
                "Set AZURE_STORAGE_ACCOUNT_NAME. Do not put a storage account key in code."
            )
        if not raw_container.strip():
            raise ProcessedStoreConfigError("Set AZURE_RAW_CONTAINER.")
        if not processed_container.strip():
            raise ProcessedStoreConfigError("Set AZURE_PROCESSED_CONTAINER.")
        self.account_name = account_name.strip()
        self.raw_container = raw_container.strip()
        self.processed_container = processed_container.strip()
        if service_client is not None:
            self._service = service_client
        else:
            self._service = BlobServiceClient(
                account_url=f"https://{self.account_name}.blob.core.windows.net",
                credential=credential
                or DefaultAzureCredential(exclude_interactive_browser_credential=True),
            )

    @classmethod
    def from_env(cls) -> ProcessedDatasetStore:
        account_name = os.getenv("AZURE_STORAGE_ACCOUNT_NAME", "").strip()
        raw_container = os.getenv("AZURE_RAW_CONTAINER", "").strip() or "raw-aircraft"
        processed_container = os.getenv("AZURE_PROCESSED_CONTAINER", "").strip() or "processed-aircraft"
        return cls(
            account_name=account_name,
            raw_container=raw_container,
            processed_container=processed_container,
        )

    def list_snapshot_names(self) -> list[str]:
        container = self._service.get_container_client(self.raw_container)
        names = [
            blob.name
            for blob in container.list_blobs(name_starts_with="states_")
            if str(blob.name).endswith(".json")
        ]
        names.sort()
        return names

    def download_snapshot(self, name: str) -> bytes:
        blob = self._service.get_blob_client(container=self.raw_container, blob=name)
        return blob.download_blob().readall()

    def acquire_lock(self) -> Any | None:
        """Hold the processing lock, or return None when another run holds it.

        The lock is a small blob in the processed container. It is not
        ``aircraft.parquet``. A 60-second lease expires if this process stops
        without releasing it.
        """
        blob = self._service.get_blob_client(
            container=self.processed_container,
            blob=self.LOCK_BLOB,
        )
        try:
            blob.upload_blob(b"", overwrite=False)
        except ResourceExistsError:
            pass
        try:
            return blob.acquire_lease(lease_duration=60)
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) == 409:
                return None
            raise

    def renew_lock(self, lease: Any) -> None:
        """Extend the 60-second lease while a longer rebuild is still reading."""
        lease.renew()

    def release_lock(self, lease: Any) -> None:
        lease.release()

    def upload_parquet(self, content: bytes) -> None:
        """Replace ``aircraft.parquet`` only after the full file is in memory.

        ``upload_blob`` commits the new bytes as one blob, so a failed request
        leaves the previous Parquet file in place.
        """
        blob = self._service.get_blob_client(
            container=self.processed_container,
            blob=self.OUTPUT_BLOB,
        )
        blob.upload_blob(
            content,
            overwrite=True,
            content_settings=ContentSettings(content_type="application/vnd.apache.parquet"),
        )
