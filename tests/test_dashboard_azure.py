"""Dashboard Azure source tests. Storage clients are mocked and OpenSky is not called."""

from __future__ import annotations

import io
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from azure.core.exceptions import HttpResponseError, ResourceNotFoundError
from azure.identity import CredentialUnavailableError
from azure.storage.blob._shared.response_handlers import process_storage_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard import azure_data  # noqa: E402
from dashboard.app import (  # noqa: E402
    AZURE_SOURCE,
    LOCAL_SOURCE,
    default_data_source,
    invalidate_processed_caches,
    prepare_frame,
)
from dashboard.azure_data import AzureDataError  # noqa: E402

UPDATED = datetime(2026, 11, 14, 2, 10, tzinfo=timezone.utc)


class FakeBlob:
    def __init__(self, content: bytes = b"", error: Exception | None = None) -> None:
        self.content = content
        self.error = error
        self.property_calls = 0
        self.download_calls = 0

    def get_blob_properties(self):
        self.property_calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(last_modified=UPDATED)

    def download_blob(self):
        self.download_calls += 1
        if self.error is not None:
            raise self.error
        return SimpleNamespace(readall=lambda: self.content)


class FakeService:
    def __init__(self, blob: FakeBlob, *, missing: set[str] | None = None, blobs: dict | None = None) -> None:
        self.blob = blob
        self.missing = set() if missing is None else missing
        self.blobs = blobs
        self.container = None
        self.name = None
        self.names: list[str] = []

    def get_blob_client(self, container: str, blob: str) -> FakeBlob:
        self.container = container
        self.name = blob
        self.names.append(blob)
        if self.blobs is not None and blob in self.blobs:
            return self.blobs[blob]
        if blob in self.missing:
            return FakeBlob(error=sdk_blob_not_found())
        return self.blob


class _BlobErrorResponse:
    """Empty-body 404 matching a live ``get_blob_properties`` miss.

    The storage service returns ``x-ms-error-code`` and no JSON body.
    ``process_storage_error`` then sets ``error_code`` and leaves ``error`` as None.
    """

    def __init__(self, code: str = "BlobNotFound") -> None:
        self.status_code = 404
        self.reason = "The specified blob does not exist."
        self.headers = {"x-ms-error-code": code}
        self.content_type = None

    def text(self, encoding=None):
        del encoding
        return ""

    def read(self):
        return b""


def sdk_blob_not_found() -> ResourceNotFoundError:
    """Raise and return the exception the Azure SDK raises for a missing blob."""

    raw = ResourceNotFoundError(
        message="Operation returned an invalid status 'The specified blob does not exist.'",
        response=_BlobErrorResponse(),
    )
    try:
        process_storage_error(raw)
    except ResourceNotFoundError as exc:
        return exc
    raise AssertionError("process_storage_error did not raise ResourceNotFoundError")


def _parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow", index=False)
    return buffer.getvalue()


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "icao24": ["abc123", "abc123"],
            "callsign": ["TST123", "TST123"],
            "latitude": [26.7, 26.71],
            "longitude": [-80.2, -80.21],
            "altitude_ft": [1000.0, 1100.0],
            "speed_knots": [200.0, 210.0],
            "observed_at": pd.to_datetime(
                ["2026-11-14T02:00:00Z", "2026-11-14T02:10:00Z"],
                utc=True,
            ),
        }
    )


def test_bootstrap_checkpoint_is_invisible_to_dashboard_and_training_loader() -> None:
    content = _parquet_bytes(_sample_frame())
    legacy = FakeBlob(content)
    service = FakeService(
        legacy,
        blobs={
            "bootstrap.json": FakeBlob(
                b'{"schema": 1, "parquet_blob": "bootstrap/versions/v1/aircraft.parquet"}\n'
            ),
            "bootstrap/versions/v1/aircraft.parquet": FakeBlob(b"partial-bootstrap-bytes"),
            "aircraft.parquet": legacy,
        },
        missing={"current.json"},
    )

    downloaded, _modified, blob_name = azure_data.download_committed_dataset(
        service_client=service,
        account_name="stskysafedev",
        container_name="processed-aircraft",
    )

    assert blob_name == "aircraft.parquet"
    assert downloaded == content
    assert service.names == ["current.json", "aircraft.parquet"]
    trainer = (ROOT / "scripts" / "train_anomaly_models.py").read_text(encoding="utf-8")
    assert "download_committed_dataset" in trainer
    assert "does not read" in trainer
    assert "bootstrap.json" in trainer


def test_absent_current_json_uses_legacy_parquet_for_sdk_blob_not_found(caplog) -> None:
    missing = sdk_blob_not_found()
    assert missing.status_code == 404
    assert missing.error is None
    assert missing.error_code == "BlobNotFound"
    assert missing.response.headers["x-ms-error-code"] == "BlobNotFound"

    content = _parquet_bytes(_sample_frame())
    service = FakeService(
        FakeBlob(content),
        blobs={
            "bootstrap.json": FakeBlob(
                b'{"schema": 1, "parquet_blob": "bootstrap/versions/v1/aircraft.parquet"}\n'
            ),
            "aircraft.parquet": FakeBlob(content),
        },
        missing={"current.json"},
    )

    with caplog.at_level(logging.WARNING, logger="skysafe.dashboard"):
        downloaded, _modified, blob_name = azure_data.download_committed_dataset(
            service_client=service,
            account_name="stskysafedev",
            container_name="processed-aircraft",
        )

    assert blob_name == "aircraft.parquet"
    assert downloaded == content
    assert service.names == ["current.json", "aircraft.parquet"]
    assert "bootstrap.json" not in service.names
    assert "read failed" not in caplog.text


def test_download_reads_the_processed_blob_and_parses_parquet() -> None:
    content = _parquet_bytes(_sample_frame())
    blob = FakeBlob(content)
    service = FakeService(blob, missing={"current.json"})

    downloaded, modified = azure_data.download_aircraft_parquet(
        service_client=service,
        account_name="stskysafedev",
        container_name="processed-aircraft",
    )
    frame = azure_data.read_parquet_bytes(downloaded)

    assert service.container == "processed-aircraft"
    assert service.name == "aircraft.parquet"
    assert modified == UPDATED
    assert len(frame) == 2
    assert set(frame["icao24"]) == {"abc123"}


def test_local_and_azure_frames_share_dashboard_columns() -> None:
    original = _sample_frame()
    azure_frame = prepare_frame(azure_data.read_parquet_bytes(_parquet_bytes(original)))
    local_frame = prepare_frame(original)

    assert list(azure_frame.columns) == list(local_frame.columns)
    assert azure_frame["altitude_ft"].iloc[1] == pytest.approx(1100.0)


def test_missing_blob_reports_the_processed_path(caplog) -> None:
    service = FakeService(FakeBlob(error=sdk_blob_not_found()))

    with caplog.at_level(logging.WARNING, logger="skysafe.dashboard"):
        with pytest.raises(AzureDataError, match="aircraft.parquet was not found"):
            azure_data.download_aircraft_parquet(
                service_client=service,
                account_name="stskysafedev",
                container_name="processed-aircraft",
            )

    assert caplog.text.count("read failed") == 1


def test_missing_container_is_named() -> None:
    error = ResourceNotFoundError(message="missing")
    error.error_code = "ContainerNotFound"
    service = FakeService(FakeBlob(error=error))

    with pytest.raises(AzureDataError, match="processed-aircraft"):
        azure_data.download_aircraft_parquet(
            service_client=service,
            account_name="stskysafedev",
            container_name="processed-aircraft",
        )


def test_expired_azure_cli_credentials() -> None:
    service = FakeService(FakeBlob(error=CredentialUnavailableError(message="no cli")))

    with pytest.raises(AzureDataError, match="az login"):
        azure_data.download_aircraft_parquet(service_client=service, account_name="stskysafedev")


def test_permission_error_asks_for_reader_role() -> None:
    response = SimpleNamespace(status_code=403, reason="Forbidden", headers={}, text=lambda encoding=None: "")
    service = FakeService(FakeBlob(error=HttpResponseError(response=response, message="denied")))

    with pytest.raises(AzureDataError, match="Storage Blob Data Reader"):
        azure_data.download_aircraft_parquet(
            service_client=service,
            account_name="stskysafedev",
            container_name="processed-aircraft",
        )


def test_empty_parquet_table_is_readable() -> None:
    content = _parquet_bytes(pd.DataFrame(columns=["icao24", "latitude", "longitude"]))

    frame = azure_data.read_parquet_bytes(content)

    assert frame.empty
    assert "icao24" in frame.columns


def test_corrupt_parquet_does_not_fall_back() -> None:
    with pytest.raises(AzureDataError, match="not a readable Parquet file"):
        azure_data.read_parquet_bytes(b"this is not parquet")


def test_default_source_stays_local_unless_azure_is_configured(monkeypatch) -> None:
    monkeypatch.delenv("SKYSAFE_DATA_SOURCE", raising=False)
    assert default_data_source() == LOCAL_SOURCE
    monkeypatch.setenv("SKYSAFE_DATA_SOURCE", "azure")
    assert default_data_source() == AZURE_SOURCE
    monkeypatch.setenv("SKYSAFE_DATA_SOURCE", "local")
    assert default_data_source() == LOCAL_SOURCE


def test_refresh_clears_only_the_processed_data_caches(monkeypatch) -> None:
    cleared: list[str] = []
    monkeypatch.setattr(
        "dashboard.app.cached_local_aircraft.clear",
        lambda: cleared.append("local"),
    )
    monkeypatch.setattr(
        "dashboard.app.cached_azure_aircraft.clear",
        lambda: cleared.append("azure"),
    )

    invalidate_processed_caches()

    assert cleared == ["local", "azure"]


def test_sidebar_defaults_to_local_and_can_refresh() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception

    radio = app.sidebar.radio[0]
    assert radio.label == "Data Source"
    assert radio.options == [LOCAL_SOURCE, AZURE_SOURCE]
    assert radio.value == LOCAL_SOURCE
    assert app.sidebar.button[0].label == "Refresh Data"

    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.sidebar.radio[0].value == LOCAL_SOURCE


def _pointer(parquet_blob: str) -> bytes:
    return json.dumps(
        {
            "schema": 1,
            "version_id": "v1",
            "parquet_blob": parquet_blob,
            "manifest_blob": "versions/v1/manifest.json",
        }
    ).encode("utf-8")


def test_committed_pointer_is_read_instead_of_legacy_parquet() -> None:
    content = _parquet_bytes(_sample_frame())
    version = "versions/v1/aircraft.parquet"
    service = FakeService(
        FakeBlob(b"legacy-parquet"),
        blobs={
            "current.json": FakeBlob(_pointer(version)),
            version: FakeBlob(content),
        },
    )

    downloaded, modified, blob_name = azure_data.download_committed_dataset(
        service_client=service,
        account_name="stskysafedev",
        container_name="processed-aircraft",
    )

    assert blob_name == version
    assert downloaded == content
    assert modified == UPDATED
    assert service.names == ["current.json", version]


def test_corrupt_pointer_does_not_fall_back_to_legacy_parquet() -> None:
    service = FakeService(
        FakeBlob(_parquet_bytes(_sample_frame())),
        blobs={"current.json": FakeBlob(b"not-json")},
    )

    with pytest.raises(AzureDataError, match="Legacy aircraft.parquet was not read"):
        azure_data.download_committed_dataset(
            service_client=service,
            account_name="stskysafedev",
            container_name="processed-aircraft",
        )

    assert service.names == ["current.json"]


def test_unreadable_committed_version_does_not_fall_back_to_legacy_parquet() -> None:
    version = "versions/missing/aircraft.parquet"
    service = FakeService(
        FakeBlob(_parquet_bytes(_sample_frame())),
        blobs={"current.json": FakeBlob(_pointer(version))},
        missing={version},
    )

    with pytest.raises(AzureDataError, match="Legacy aircraft.parquet was not read"):
        azure_data.download_committed_dataset(
            service_client=service,
            account_name="stskysafedev",
            container_name="processed-aircraft",
        )

    assert "aircraft.parquet" not in service.names
    assert service.names == ["current.json", version]
