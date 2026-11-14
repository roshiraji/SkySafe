"""Tests for scheduled OpenSky ingestion. HTTP and Azure calls are mocked."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from azure.core.exceptions import ResourceExistsError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "azure_functions"))

from blob_upload import BlobSnapshotUploader, BlobUploadConfigError  # noqa: E402
from ingest_job import run_scheduled_ingestion  # noqa: E402
from ingestion.opensky_client import (  # noqa: E402
    OpenSkyAPIError,
    OpenSkyAuthError,
    OpenSkyRateLimitError,
    OpenSkyTimeoutError,
    serialize_raw_payload,
    snapshot_filename,
)

FIXED = datetime(2024, 3, 15, 18, 30, 45, 123456, tzinfo=timezone.utc)
PAYLOAD = {"time": 1710000000, "states": [["abc123", "TEST1"]]}


class FakeClient:
    def __init__(self, payload=None, error: Exception | None = None) -> None:
        self.payload = PAYLOAD if payload is None else payload
        self.error = error
        self.calls = 0

    def fetch_states(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.payload


class MemoryBlob:
    def __init__(self, store: dict[tuple[str, str], bytes], container: str, name: str) -> None:
        self.store = store
        self.container = container
        self.name = name
        self.overwrite_flags: list[bool] = []

    def upload_blob(self, data: bytes, overwrite: bool = False, **_kwargs) -> None:
        self.overwrite_flags.append(overwrite)
        key = (self.container, self.name)
        if key in self.store:
            raise ResourceExistsError()
        if overwrite:
            raise AssertionError("Snapshots must not be uploaded with overwrite=True.")
        self.store[key] = data


class MemoryBlobService:
    def __init__(self, existing: dict[tuple[str, str], bytes] | None = None) -> None:
        self.store = existing or {}
        self.clients: list[MemoryBlob] = []

    def get_blob_client(self, container: str, blob: str) -> MemoryBlob:
        client = MemoryBlob(self.store, container, blob)
        self.clients.append(client)
        return client


class RecordingUploader:
    def __init__(self, error: Exception | None = None) -> None:
        self.account_name = "stskysafedev"
        self.container = "raw-aircraft"
        self.error = error
        self.uploads: list[tuple[str, bytes]] = []

    def upload_new_snapshot(self, filename: str, content: bytes) -> str:
        self.uploads.append((filename, content))
        if self.error is not None:
            raise self.error
        return filename


def _uploader(service: MemoryBlobService | None = None) -> BlobSnapshotUploader:
    return BlobSnapshotUploader(
        account_name="stskysafedev",
        container="raw-aircraft",
        service_client=service or MemoryBlobService(),
    )


def test_ingestion_uses_the_opensky_client_and_raw_container() -> None:
    client = FakeClient()
    uploader = RecordingUploader()

    result = run_scheduled_ingestion(
        client=client,
        uploader=uploader,
        clock=lambda: FIXED,
    )

    assert client.calls == 1
    assert result.container == "raw-aircraft"
    assert result.account_name == "stskysafedev"
    assert result.blob_name == "states_20240315T183045123456Z.json"
    assert result.state_count == 1
    filename, body = uploader.uploads[0]
    assert filename == result.blob_name
    assert json.loads(body.decode("utf-8")) == PAYLOAD
    assert body.decode("utf-8") == serialize_raw_payload(PAYLOAD)


def test_snapshot_names_are_unique_for_different_times() -> None:
    first = snapshot_filename(FIXED)
    second = snapshot_filename(FIXED.replace(microsecond=123457))

    assert first != second
    assert first.startswith("states_")
    assert first.endswith("Z.json")


def test_existing_blob_is_not_overwritten() -> None:
    filename = snapshot_filename(FIXED)
    service = MemoryBlobService(existing={("raw-aircraft", filename): b"old"})
    uploader = _uploader(service)

    stored = uploader.upload_new_snapshot(filename, b'{"time": 1}\n')

    assert stored != filename
    assert service.store[("raw-aircraft", filename)] == b"old"
    assert ("raw-aircraft", stored) in service.store
    assert all(flag is False for client in service.clients for flag in client.overwrite_flags)


def test_opensky_errors_are_logged_and_not_retried_here(caplog: pytest.LogCaptureFixture) -> None:
    cases = [
        OpenSkyTimeoutError("timed out after 15 seconds"),
        OpenSkyRateLimitError("OpenSky rate limit exceeded.", retry_after=3600, remaining=0),
        OpenSkyAuthError("OpenSky rejected the access token."),
        OpenSkyAPIError("OpenSky request failed with HTTP 500.", status_code=500),
    ]
    for error in cases:
        client = FakeClient(error=error)
        uploader = RecordingUploader()
        with caplog.at_level(logging.ERROR, logger="skysafe.ingestion"):
            with pytest.raises(type(error)):
                run_scheduled_ingestion(client=client, uploader=uploader, clock=lambda: FIXED)
        assert client.calls == 1
        assert uploader.uploads == []
    assert "timed out" in caplog.text
    assert "rate limit" in caplog.text.casefold()
    assert "authentication failed" in caplog.text.casefold()
    assert "API request failed" in caplog.text


def test_azure_upload_failure_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient()
    uploader = RecordingUploader(error=RuntimeError("access denied"))

    with caplog.at_level(logging.ERROR, logger="skysafe.ingestion"):
        with pytest.raises(RuntimeError, match="access denied"):
            run_scheduled_ingestion(client=client, uploader=uploader, clock=lambda: FIXED)

    assert client.calls == 1
    assert "Azure Blob upload failed" in caplog.text
    assert "RuntimeError" in caplog.text


def test_storage_account_must_be_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME", raising=False)

    with pytest.raises(BlobUploadConfigError, match="AZURE_STORAGE_ACCOUNT_NAME"):
        BlobSnapshotUploader.from_env()


def test_timer_function_calls_the_ingestion_job(monkeypatch: pytest.MonkeyPatch) -> None:
    import function_app

    calls: list[bool] = []
    monkeypatch.setattr(function_app, "run_scheduled_ingestion", lambda: calls.append(True))

    class Timer:
        past_due = False

    function_app.ingest_opensky_states(Timer())

    assert calls == [True]


def test_source_does_not_embed_credentials() -> None:
    folder = ROOT / "azure_functions"
    texts = []
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if {"vendor", "__pycache__", ".venv", "venv", ".python_packages"} & set(path.parts):
            continue
        if path.suffix.lower() not in {".py", ".json", ".ps1", ".example", ".txt"}:
            if path.name != "local.settings.json.example":
                continue
        texts.append(path.read_text(encoding="utf-8"))
    combined = "\n".join(texts)
    assert "AccountKey=" not in combined
    assert "SharedAccessSignature" not in combined
    assert "DefaultEndpointsProtocol=" not in combined
    assert 'OPENSKY_CLIENT_SECRET": ""' in (folder / "local.settings.json.example").read_text(
        encoding="utf-8"
    )
    function_source = (folder / "function_app.py").read_text(encoding="utf-8")
    assert '%OPENSKY_SCHEDULE%' in function_source
    assert "run_on_startup=False" in function_source
    assert "run_scheduled_ingestion" in function_source
