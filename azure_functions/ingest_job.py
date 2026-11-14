"""One scheduled OpenSky fetch and Blob Storage upload.

The OpenSky HTTP client is the same module the local program uses.
This job does not score anomalies and does not add its own retry loop.
Short HTTP 429 waits stay inside OpenSkyClient, which already stops when
the API asks for a long delay.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from blob_upload import BlobSnapshotUploader
from ingestion.opensky_client import (
    OpenSkyAPIError,
    OpenSkyAuthError,
    OpenSkyClient,
    OpenSkyConfig,
    OpenSkyConfigError,
    OpenSkyError,
    OpenSkyRateLimitError,
    OpenSkyTimeoutError,
    serialize_raw_payload,
    snapshot_filename,
)

logger = logging.getLogger("skysafe.ingestion")


@dataclass(frozen=True)
class IngestResult:
    """What one successful run stored."""

    blob_name: str
    container: str
    account_name: str
    state_count: int | None


def run_scheduled_ingestion(
    *,
    client: OpenSkyClient | None = None,
    uploader: BlobSnapshotUploader | None = None,
    clock: Callable[[], datetime] | None = None,
    log: logging.Logger | None = None,
) -> IngestResult:
    """Fetch one OpenSky response and upload the original JSON document."""
    active_log = log or logger
    now = clock or (lambda: datetime.now(timezone.utc))

    try:
        opensky = client or OpenSkyClient(config=OpenSkyConfig.from_env())
    except (OpenSkyConfigError, OpenSkyError) as exc:
        active_log.error("OpenSky configuration failed: %s", exc)
        raise

    try:
        blob = uploader or BlobSnapshotUploader.from_env()
    except Exception as exc:
        active_log.error("Azure storage configuration failed: %s", exc)
        raise

    moment = now()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    else:
        moment = moment.astimezone(timezone.utc)

    try:
        payload = opensky.fetch_states()
    except OpenSkyTimeoutError as exc:
        active_log.error("OpenSky request timed out: %s", exc)
        raise
    except OpenSkyRateLimitError as exc:
        active_log.error(
            "OpenSky rate limit reached (retry_after=%s seconds, remaining=%s). "
            "This run will not keep retrying. %s",
            exc.retry_after,
            exc.remaining,
            exc,
        )
        raise
    except OpenSkyAuthError as exc:
        active_log.error("OpenSky authentication failed: %s", exc)
        raise
    except OpenSkyAPIError as exc:
        active_log.error("OpenSky API request failed: %s", exc)
        raise
    except OpenSkyError as exc:
        active_log.error("OpenSky ingestion failed: %s", exc)
        raise

    body = serialize_raw_payload(payload).encode("utf-8")
    blob_name = snapshot_filename(moment)
    try:
        stored_name = blob.upload_new_snapshot(blob_name, body)
    except Exception as exc:
        active_log.error(
            "Azure Blob upload failed (%s). Snapshot %s was not replaced.",
            type(exc).__name__,
            blob_name,
        )
        raise

    state_count = _state_count(payload)
    active_log.info(
        "Uploaded OpenSky snapshot %s to %s/%s (%s state vectors). "
        "This is a saved response, not anomaly detection.",
        stored_name,
        blob.account_name,
        blob.container,
        "unknown" if state_count is None else state_count,
    )
    return IngestResult(
        blob_name=stored_name,
        container=blob.container,
        account_name=blob.account_name,
        state_count=state_count,
    )


def _state_count(payload: dict[str, Any]) -> int | None:
    states = payload.get("states")
    if isinstance(states, list):
        return len(states)
    return None
