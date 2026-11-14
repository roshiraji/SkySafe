"""Upload one OpenSky JSON snapshot to Azure Blob Storage.

Authentication uses DefaultAzureCredential:

- On a developer machine, Azure CLI credentials from ``az login`` are used.
- In the Function App, the system-assigned managed identity is used.

No storage account key or connection string is read by this module.
"""

from __future__ import annotations

import os
from pathlib import PurePosixPath
from typing import Any
from uuid import uuid4

from azure.core.exceptions import ResourceExistsError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContentSettings


class BlobUploadConfigError(RuntimeError):
    """Raised when the storage account is not configured."""


class BlobSnapshotUploader:
    """Stores a new JSON blob and refuses to overwrite an existing name."""

    def __init__(
        self,
        account_name: str,
        container: str,
        service_client: Any | None = None,
        credential: Any | None = None,
    ) -> None:
        if not account_name.strip():
            raise BlobUploadConfigError(
                "Set AZURE_STORAGE_ACCOUNT_NAME. Do not put a storage account key in code."
            )
        if not container.strip():
            raise BlobUploadConfigError("Set AZURE_RAW_CONTAINER.")
        self.account_name = account_name.strip()
        self.container = container.strip()
        if service_client is not None:
            self._service = service_client
        else:
            self._service = BlobServiceClient(
                account_url=f"https://{self.account_name}.blob.core.windows.net",
                credential=credential
                or DefaultAzureCredential(exclude_interactive_browser_credential=True),
            )

    @classmethod
    def from_env(cls) -> BlobSnapshotUploader:
        account_name = os.getenv("AZURE_STORAGE_ACCOUNT_NAME", "").strip()
        container = os.getenv("AZURE_RAW_CONTAINER", "").strip() or "raw-aircraft"
        return cls(account_name=account_name, container=container)

    def upload_new_snapshot(self, filename: str, content: bytes) -> str:
        """Upload ``content`` under ``filename`` without replacing an existing blob.

        If that name is already present, a short suffix is added and the new
        name is uploaded. The original blob is left unchanged.
        """
        stored_name = self._upload_once(filename, content)
        if stored_name is not None:
            return stored_name

        path = PurePosixPath(filename)
        suffix = path.suffix or ".json"
        alternate = f"{path.stem}_{uuid4().hex[:8]}{suffix}"
        stored_name = self._upload_once(alternate, content)
        if stored_name is None:
            raise ResourceExistsError(
                f"Could not store {filename} without overwriting an existing blob."
            )
        return stored_name

    def _upload_once(self, blob_name: str, content: bytes) -> str | None:
        client = self._service.get_blob_client(container=self.container, blob=blob_name)
        try:
            client.upload_blob(
                content,
                overwrite=False,
                content_settings=ContentSettings(content_type="application/json"),
            )
        except ResourceExistsError:
            return None
        return blob_name
