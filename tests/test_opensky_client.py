"""Unit tests for the OpenSky client. HTTP calls are mocked."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from ingestion.opensky_client import (
    DEFAULT_BOUNDING_BOX,
    BoundingBox,
    OpenSkyAPIError,
    OpenSkyAuthError,
    OpenSkyClient,
    OpenSkyConfig,
    OpenSkyConfigError,
    OpenSkyRateLimitError,
    OpenSkyTimeoutError,
    TokenManager,
    latest_raw_path,
    state_vectors_to_records,
)

ENV_KEYS = (
    "OPENSKY_CLIENT_ID",
    "OPENSKY_CLIENT_SECRET",
    "OPENSKY_TIMEOUT",
    "OPENSKY_MAX_RETRIES",
    "OPENSKY_MAX_RETRY_WAIT",
    "OPENSKY_LAMIN",
    "OPENSKY_LOMIN",
    "OPENSKY_LAMAX",
    "OPENSKY_LOMAX",
    "OPENSKY_RAW_DIR",
    "OPENSKY_STATES_URL",
    "OPENSKY_TOKEN_URL",
)

SAMPLE_PAYLOAD = {
    "time": 1710000000,
    "states": [
        [
            "a1b2c3",
            "AAL123  ",
            "United States",
            1710000000,
            1710000005,
            -80.15,
            26.70,
            3500.0,
            False,
            120.5,
            180.0,
            -1.2,
            None,
            3600.0,
            "1200",
            False,
            0,
            4,
        ],
        "not-a-vector",
    ],
}

FIXED_NOW = datetime(2024, 3, 15, 18, 30, 45, 123456, tzinfo=timezone.utc)


class FakeResponse:
    def __init__(self, status_code: int, payload=None, headers=None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text
        self.ok = 200 <= status_code < 300

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        if self._payload is None:
            raise ValueError("response has no JSON body")
        return self._payload


class RecordingSession:
    """Minimal requests.Session stand-in that records calls and returns a queue."""

    def __init__(self) -> None:
        self.get_calls: list[dict] = []
        self.post_calls: list[dict] = []
        self._get_items: list = []
        self._post_items: list = []
        self._get_index = 0
        self._post_index = 0

    def queue_get(self, responses) -> None:
        self._get_items = list(responses) if isinstance(responses, list) else [responses]

    def queue_post(self, responses) -> None:
        self._post_items = list(responses) if isinstance(responses, list) else [responses]

    def get(self, url, params=None, headers=None, timeout=None):
        self.get_calls.append(
            {"url": url, "params": params, "headers": headers, "timeout": timeout}
        )
        return self._next(self._get_items, "_get_index")

    def post(self, url, data=None, headers=None, timeout=None):
        self.post_calls.append(
            {"url": url, "data": data, "headers": headers, "timeout": timeout}
        )
        return self._next(self._post_items, "_post_index")

    def _next(self, items: list, index_name: str):
        if not items:
            raise AssertionError(f"No queued {index_name} response")
        index = getattr(self, index_name)
        item = items[min(index, len(items) - 1)]
        setattr(self, index_name, index + 1)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def clear_opensky_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _config(tmp_path: Path, **overrides) -> OpenSkyConfig:
    values = {
        "client_id": None,
        "client_secret": None,
        "bounding_box": BoundingBox(**DEFAULT_BOUNDING_BOX),
        "timeout": 15.0,
        "states_url": "https://opensky.test/api/states/all",
        "token_url": "https://auth.opensky.test/token",
        "raw_dir": tmp_path / "raw",
        "max_retries": 2,
        "max_retry_wait": 5.0,
    }
    values.update(overrides)
    return OpenSkyConfig(**values)


def _client(config: OpenSkyConfig, session, sleep=None, clock=None) -> OpenSkyClient:
    return OpenSkyClient(
        config=config,
        session=session,
        sleep=sleep or (lambda _seconds: None),
        clock=clock or (lambda: FIXED_NOW),
    )


def test_default_bounding_box_covers_palm_beach_county() -> None:
    box = BoundingBox(**DEFAULT_BOUNDING_BOX)
    box.validate()
    assert 26.3 <= box.lamin < box.lamax <= 27.1
    assert -81.0 <= box.lomin < box.lomax <= -80.0
    assert box.area_sq_degrees < 25


def test_bounding_box_rejects_inverted_or_out_of_range_values() -> None:
    with pytest.raises(ValueError, match="lamin"):
        BoundingBox(lamin=27.0, lomin=-80.5, lamax=26.0, lomax=-80.1).validate()
    with pytest.raises(ValueError, match="lomin"):
        BoundingBox(lamin=26.0, lomin=-80.0, lamax=27.0, lomax=-80.5).validate()
    with pytest.raises(ValueError, match="Latitude"):
        BoundingBox(lamin=-91.0, lomin=-80.5, lamax=26.0, lomax=-80.1).validate()


def test_from_env_uses_palm_beach_defaults_and_anonymous_access(
    clear_opensky_env: None,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENSKY_TIMEOUT=9\n", encoding="utf-8")

    config = OpenSkyConfig.from_env(env_file=env_file, project_root=tmp_path)

    assert config.authenticated is False
    assert config.client_id is None
    assert config.client_secret is None
    assert config.timeout == 9
    assert config.bounding_box.as_params() == DEFAULT_BOUNDING_BOX
    assert config.raw_dir == tmp_path / "data" / "raw"


def test_from_env_reads_credentials_and_bounding_box_overrides(
    clear_opensky_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENSKY_CLIENT_ID", "client-from-env")
    monkeypatch.setenv("OPENSKY_CLIENT_SECRET", "secret-from-env")
    monkeypatch.setenv("OPENSKY_LAMIN", "26.40")
    monkeypatch.setenv("OPENSKY_LOMIN", "-80.80")
    monkeypatch.setenv("OPENSKY_LAMAX", "26.90")
    monkeypatch.setenv("OPENSKY_LOMAX", "-80.10")
    monkeypatch.setenv("OPENSKY_RAW_DIR", "custom/raw")

    config = OpenSkyConfig.from_env(env_file=tmp_path / "missing.env", project_root=tmp_path)

    assert config.client_id == "client-from-env"
    assert config.client_secret == "secret-from-env"
    assert config.bounding_box.as_params() == {
        "lamin": 26.40,
        "lomin": -80.80,
        "lamax": 26.90,
        "lomax": -80.10,
    }
    assert config.raw_dir == tmp_path / "custom" / "raw"


def test_from_env_rejects_partial_credentials(
    clear_opensky_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENSKY_CLIENT_ID", "only-id")
    with pytest.raises(OpenSkyConfigError, match="OPENSKY_CLIENT_ID"):
        OpenSkyConfig.from_env(env_file=tmp_path / "missing.env", project_root=tmp_path)


def test_from_env_rejects_invalid_timeout(
    clear_opensky_env: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENSKY_TIMEOUT", "0")
    with pytest.raises(OpenSkyConfigError, match="OPENSKY_TIMEOUT"):
        OpenSkyConfig.from_env(env_file=tmp_path / "missing.env", project_root=tmp_path)


def test_anonymous_fetch_sends_bounding_box_and_timeout(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_get(
        FakeResponse(200, SAMPLE_PAYLOAD, headers={"X-Rate-Limit-Remaining": "399"})
    )
    config = _config(tmp_path, timeout=7.5)
    client = _client(config, session)

    payload = client.fetch_states()

    assert payload["time"] == SAMPLE_PAYLOAD["time"]
    assert payload["states"] == SAMPLE_PAYLOAD["states"]
    assert client.last_rate_limit_remaining == 399
    assert session.get_calls == [
        {
            "url": config.states_url,
            "params": config.bounding_box.as_params(),
            "headers": None,
            "timeout": 7.5,
        }
    ]
    assert session.post_calls == []


def test_authenticated_fetch_uses_bearer_token_from_env_credentials(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_post(FakeResponse(200, {"access_token": "token-from-server", "expires_in": 1800}))
    session.queue_get(FakeResponse(200, SAMPLE_PAYLOAD))
    config = _config(tmp_path, client_id="id-from-env", client_secret="secret-from-env")
    client = _client(config, session)

    client.fetch_states()
    client.fetch_states()

    assert len(session.post_calls) == 1
    token_call = session.post_calls[0]
    assert token_call["url"] == config.token_url
    assert token_call["timeout"] == config.timeout
    assert token_call["data"] == {
        "grant_type": "client_credentials",
        "client_id": "id-from-env",
        "client_secret": "secret-from-env",
    }
    assert session.get_calls[0]["headers"] == {"Authorization": "Bearer token-from-server"}
    assert session.get_calls[1]["headers"] == {"Authorization": "Bearer token-from-server"}


def test_expired_token_is_refreshed_once_after_401(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_post(
        [
            FakeResponse(200, {"access_token": "first-token", "expires_in": 1800}),
            FakeResponse(200, {"access_token": "refreshed-token", "expires_in": 1800}),
        ]
    )
    session.queue_get(
        [
            FakeResponse(401, {"message": "expired"}),
            FakeResponse(200, SAMPLE_PAYLOAD),
        ]
    )
    client = _client(
        _config(tmp_path, client_id="id-from-env", client_secret="secret-from-env"),
        session,
    )

    assert client.fetch_states()["time"] == SAMPLE_PAYLOAD["time"]
    assert [call["headers"]["Authorization"] for call in session.get_calls] == [
        "Bearer first-token",
        "Bearer refreshed-token",
    ]


def test_second_401_raises_auth_error(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_post(FakeResponse(200, {"access_token": "token", "expires_in": 60}))
    session.queue_get(FakeResponse(401, text="unauthorized"))
    client = _client(
        _config(tmp_path, client_id="id-from-env", client_secret="secret-from-env"),
        session,
    )

    with pytest.raises(OpenSkyAuthError, match="access token"):
        client.fetch_states()
    assert len(session.get_calls) == 2


def test_rejected_client_credentials_raise_auth_error(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_post(FakeResponse(401, {"error": "invalid_client"}))
    client = _client(
        _config(tmp_path, client_id="id-from-env", client_secret="secret-from-env"),
        session,
    )

    with pytest.raises(OpenSkyAuthError, match="client credentials"):
        client.fetch_states()
    assert session.get_calls == []


def test_token_request_timeout(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_post(requests.Timeout("token deadline"))
    client = _client(
        _config(tmp_path, client_id="id-from-env", client_secret="secret-from-env", timeout=4),
        session,
    )

    with pytest.raises(OpenSkyTimeoutError, match="4"):
        client.fetch_states()


def test_token_is_refreshed_when_cached_token_expires() -> None:
    moments = iter(
        [
            FIXED_NOW,
            FIXED_NOW,
            FIXED_NOW + timedelta(hours=1),
            FIXED_NOW + timedelta(hours=1),
        ]
    )
    session = RecordingSession()
    session.queue_post(
        [
            FakeResponse(200, {"access_token": "token-a", "expires_in": 60}),
            FakeResponse(200, {"access_token": "token-b", "expires_in": 60}),
        ]
    )
    manager = TokenManager(
        client_id="id-from-env",
        client_secret="secret-from-env",
        token_url="https://auth.opensky.test/token",
        timeout=5,
        session=session,
        clock=lambda: next(moments),
        refresh_margin_seconds=30,
    )

    assert manager.get_token() == "token-a"
    assert manager.get_token() == "token-b"
    assert len(session.post_calls) == 2


def test_rate_limit_retries_then_succeeds(tmp_path: Path) -> None:
    sleeps: list[float] = []
    session = RecordingSession()
    session.queue_get(
        [
            FakeResponse(
                429,
                text="slow down",
                headers={
                    "X-Rate-Limit-Retry-After-Seconds": "2",
                    "X-Rate-Limit-Remaining": "0",
                },
            ),
            FakeResponse(200, SAMPLE_PAYLOAD, headers={"X-Rate-Limit-Remaining": "398"}),
        ]
    )
    client = _client(_config(tmp_path), session, sleep=sleeps.append)

    assert client.fetch_states()["time"] == SAMPLE_PAYLOAD["time"]
    assert sleeps == [2.0]
    assert client.last_rate_limit_remaining == 398


def test_rate_limit_with_long_retry_after_does_not_sleep(tmp_path: Path) -> None:
    sleeps: list[float] = []
    session = RecordingSession()
    session.queue_get(
        FakeResponse(
            429,
            headers={
                "X-Rate-Limit-Retry-After-Seconds": "3600",
                "X-Rate-Limit-Remaining": "0",
            },
        )
    )
    client = _client(_config(tmp_path, max_retry_wait=5), session, sleep=sleeps.append)

    with pytest.raises(OpenSkyRateLimitError) as exc_info:
        client.fetch_states()

    assert exc_info.value.retry_after == 3600
    assert exc_info.value.remaining == 0
    assert sleeps == []


def test_rate_limit_is_raised_after_retries_are_exhausted(tmp_path: Path) -> None:
    sleeps: list[float] = []
    session = RecordingSession()
    session.queue_get(FakeResponse(429, headers={"Retry-After": "1"}))
    client = _client(_config(tmp_path, max_retries=1), session, sleep=sleeps.append)

    with pytest.raises(OpenSkyRateLimitError, match="rate limit"):
        client.fetch_states()

    assert sleeps == [1.0]
    assert len(session.get_calls) == 2


def test_http_error_includes_status_and_does_not_save(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_get(FakeResponse(503, text="unavailable"))
    client = _client(_config(tmp_path), session)

    with pytest.raises(OpenSkyAPIError, match="503") as exc_info:
        client.ingest()

    assert exc_info.value.status_code == 503
    assert list(tmp_path.rglob("*.json")) == []


def test_timeout_is_raised(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_get(requests.Timeout("deadline exceeded"))
    client = _client(_config(tmp_path, timeout=3), session)

    with pytest.raises(OpenSkyTimeoutError, match="3"):
        client.fetch_states()


def test_connection_error_is_wrapped(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_get(requests.ConnectionError("network down"))
    client = _client(_config(tmp_path), session)

    with pytest.raises(OpenSkyAPIError, match="network down"):
        client.fetch_states()


def test_invalid_json_raises_api_error(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_get(FakeResponse(200, payload=ValueError("not json")))
    client = _client(_config(tmp_path), session)

    with pytest.raises(OpenSkyAPIError, match="not valid JSON"):
        client.fetch_states()


def test_ingest_saves_unmodified_timestamped_json(tmp_path: Path) -> None:
    session = RecordingSession()
    session.queue_get(FakeResponse(200, SAMPLE_PAYLOAD))
    client = _client(_config(tmp_path), session)

    path = client.ingest()

    assert path.parent == tmp_path / "raw"
    assert path.name == "states_20240315T183045123456Z.json"
    assert json.loads(path.read_text(encoding="utf-8")) == SAMPLE_PAYLOAD
    assert latest_raw_path(path.parent) == path


def test_null_and_malformed_states_are_skipped() -> None:
    assert state_vectors_to_records({"time": 10, "states": None}) == []
    records = state_vectors_to_records(SAMPLE_PAYLOAD)
    assert len(records) == 1
    record = records[0]
    assert record["icao24"] == "a1b2c3"
    assert record["callsign"] == "AAL123"
    assert record["latitude"] == 26.70
    assert record["longitude"] == -80.15
    assert record["time"] == 1710000000
    assert record["category"] == 4


def test_latest_raw_path_picks_lexicographically_newest(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    older = raw_dir / "states_20240101T000000000000Z.json"
    newer = raw_dir / "states_20240102T000000000000Z.json"
    older.write_text("{}\n", encoding="utf-8")
    newer.write_text("{}\n", encoding="utf-8")
    (raw_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    assert latest_raw_path(raw_dir) == newer
    assert latest_raw_path(tmp_path / "missing") is None


def test_source_does_not_embed_credentials() -> None:
    source = Path(__file__).resolve().parents[1] / "src" / "ingestion" / "opensky_client.py"
    text = source.read_text(encoding="utf-8")
    assert "your_client_secret" not in text
    assert "your_client_id" not in text
    assert "OPENSKY_CLIENT_ID" in text
    assert "OPENSKY_CLIENT_SECRET" in text
