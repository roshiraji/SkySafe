"""Read raw OpenSky snapshots and publish a versioned processed dataset.

Authentication uses DefaultAzureCredential:

- On a developer machine, Azure CLI credentials from ``az login`` are used.
- In the Function App, the system-assigned managed identity is used.

No storage account key or connection string is read by this module.
The scheduled job does not replace the legacy ``aircraft.parquet`` blob.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from azure.core import MatchConditions
from azure.core.exceptions import HttpResponseError, ResourceExistsError, ResourceNotFoundError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings


class ProcessedStoreConfigError(RuntimeError):
    """Raised when the storage account or containers are not configured."""


class PointerConflict(RuntimeError):
    """The committed dataset pointer changed after this run read it."""


@dataclass(frozen=True)
class RawSnapshot:
    """One raw JSON blob listed from the raw container."""

    name: str
    etag: str
    size_bytes: int


class ProcessedDatasetStore:
    """Blob Storage access for incremental publication of the processed table.

    ``OUTPUT_BLOB`` remains the legacy Parquet name. Incremental runs write
    ``versions/<id>/`` and ``current.json`` instead of replacing it.
    """

    OUTPUT_BLOB = "aircraft.parquet"
    LOCK_BLOB = "aircraft.processing.lock"
    POINTER_BLOB = "current.json"
    BOOTSTRAP_BLOB = "bootstrap.json"
    BOOTSTRAP_PREFIX = "bootstrap/"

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
        return [entry.name for entry in self.list_snapshot_entries()]

    def list_snapshot_entries(self) -> list[RawSnapshot]:
        container = self._service.get_container_client(self.raw_container)
        entries = []
        for blob in container.list_blobs(name_starts_with="states_"):
            name = str(blob.name)
            if not name.endswith(".json"):
                continue
            entries.append(
                RawSnapshot(
                    name=name,
                    etag="" if blob.etag is None else str(blob.etag),
                    size_bytes=int(blob.size or 0),
                )
            )
        entries.sort(key=lambda entry: entry.name)
        return entries

    def download_snapshot(self, name: str) -> bytes:
        blob = self._service.get_blob_client(container=self.raw_container, blob=name)
        return blob.download_blob().readall()

    def download_processed(self, name: str) -> tuple[bytes, str]:
        """Return processed-container bytes and the blob ETag."""

        blob = self._service.get_blob_client(container=self.processed_container, blob=name)
        properties = blob.get_blob_properties()
        content = blob.download_blob().readall()
        etag = "" if properties.etag is None else str(properties.etag)
        return content, etag

    def processed_exists(self, name: str) -> bool:
        blob = self._service.get_blob_client(container=self.processed_container, blob=name)
        try:
            blob.get_blob_properties()
        except ResourceNotFoundError:
            return False
        return True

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

    def upload_processed(self, name: str, content: bytes, content_type: str) -> None:
        """Write one versioned blob. This does not update ``current.json``."""

        blob = self._service.get_blob_client(container=self.processed_container, blob=name)
        blob.upload_blob(
            content,
            overwrite=True,
            content_settings=ContentSettings(content_type=content_type),
        )

    def commit_pointer(self, content: bytes, expected_etag: str | None) -> None:
        """Point ``current.json`` at a version that is already uploaded.

        ``expected_etag`` is None only for the first pointer. A later commit
        uses the ETag read at the start of the run. A mismatch leaves the
        previous pointer in place.
        """

        self._commit_blob(self.POINTER_BLOB, content, expected_etag, "current.json")

    def commit_bootstrap(self, content: bytes, expected_etag: str | None) -> None:
        """Record bootstrap progress. This does not create ``current.json``."""

        self._commit_blob(self.BOOTSTRAP_BLOB, content, expected_etag, "bootstrap.json")

    def delete_bootstrap_artifacts(self) -> None:
        """Remove the bootstrap checkpoint and its version files.

        ``aircraft.parquet`` and blobs under ``versions/`` are not addressed.
        Call this only after ``current.json`` names a validated dataset.
        """

        container = self._service.get_container_client(self.processed_container)
        blob = container.get_blob_client(self.BOOTSTRAP_BLOB)
        try:
            blob.delete_blob()
        except ResourceNotFoundError:
            pass
        for item in container.list_blobs(name_starts_with=self.BOOTSTRAP_PREFIX):
            container.delete_blob(item.name)

    def _commit_blob(self, blob_name: str, content: bytes, expected_etag: str | None, label: str) -> None:
        blob = self._service.get_blob_client(
            container=self.processed_container,
            blob=blob_name,
        )
        settings = ContentSettings(content_type="application/json")
        try:
            if expected_etag is None:
                blob.upload_blob(content, overwrite=False, content_settings=settings)
            else:
                blob.upload_blob(
                    content,
                    overwrite=True,
                    content_settings=settings,
                    etag=expected_etag,
                    match_condition=MatchConditions.IfNotModified,
                )
        except ResourceExistsError as exc:
            raise PointerConflict(f"{label} already exists.") from exc
        except HttpResponseError as exc:
            if getattr(exc, "status_code", None) in {409, 412}:
                raise PointerConflict(f"{label} was updated by another run.") from exc
            raise

    def list_version_ids(self) -> list[str]:
        container = self._service.get_container_client(self.processed_container)
        found: set[str] = set()
        for blob in container.list_blobs(name_starts_with="versions/"):
            parts = str(blob.name).split("/")
            if len(parts) >= 2 and parts[1]:
                found.add(parts[1])
        return sorted(found)

    def delete_version(self, version_id: str) -> None:
        """Remove one old version. The legacy Parquet blob is not addressed."""

        container = self._service.get_container_client(self.processed_container)
        prefix = f"versions/{version_id}/"
        for blob in container.list_blobs(name_starts_with=prefix):
            container.delete_blob(blob.name)

    def upload_parquet(self, content: bytes) -> None:
        """Replace the legacy ``aircraft.parquet`` blob.

        The incremental job does not call this. It is kept so a reviewed
        one-time copy can still target the old name explicitly.
        """

        self.upload_processed(
            self.OUTPUT_BLOB,
            content,
            "application/vnd.apache.parquet",
        )
