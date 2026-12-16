"""OpenSky Network client for SkySafe aircraft state-vector ingestion.

Retrieves live state vectors inside a configurable bounding box (Palm Beach
County, Florida by default), authenticates with OAuth2 client credentials
from the environment, and stores each raw JSON response on disk.

This client stores raw snapshots. It does not score anomalies.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_STATES_URL = "https://opensky-network.org/api/states/all"
DEFAULT_TOKEN_URL = (
    "https://auth.opensky-network.org/auth/realms/opensky-network/"
    "protocol/openid-connect/token"
)
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_RETRY_WAIT_SECONDS = 5.0
TOKEN_REFRESH_MARGIN_SECONDS = 30

RATE_LIMIT_RETRY_HEADER = "X-Rate-Limit-Retry-After-Seconds"
RATE_LIMIT_REMAINING_HEADER = "X-Rate-Limit-Remaining"

# Approximate WGS84 extent of Palm Beach County, Florida. The box covers the
# county from the Lake Okeechobee side to the Atlantic coast, including a
# thin coastal strip used by arriving and departing traffic. Area is well
# under 25 square degrees, so one OpenSky /states/all credit per request.
DEFAULT_BOUNDING_BOX = {
    "lamin": 26.32,
    "lomin": -80.89,
    "lamax": 26.99,
    "lomax": -80.03,
}

STATE_VECTOR_FIELDS: tuple[str, ...] = (
    "icao24",
    "callsign",
    "origin_country",
    "time_position",
    "last_contact",
    "longitude",
    "latitude",
    "baro_altitude",
    "on_ground",
    "velocity",
    "true_track",
    "vertical_rate",
    "sensors",
    "geo_altitude",
    "squawk",
    "spi",
    "position_source",
    "category",
)


class OpenSkyError(Exception):
    """Base class for OpenSky client failures."""


class OpenSkyConfigError(OpenSkyError):
    """Raised when configuration or credentials are incomplete."""


class OpenSkyAuthError(OpenSkyError):
    """Raised when authentication fails or a token cannot be obtained."""


class OpenSkyRateLimitError(OpenSkyError):
    """Raised when the API rate limit persists after configured retries."""

    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
        remaining: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.remaining = remaining


class OpenSkyAPIError(OpenSkyError):
    """Raised for unexpected HTTP responses from the OpenSky API."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OpenSkyTimeoutError(OpenSkyError):
    """Raised when a request exceeds the configured timeout."""


@dataclass(frozen=True)
class BoundingBox:
    """WGS84 latitude/longitude window passed to ``/states/all``."""

    lamin: float
    lomin: float
    lamax: float
    lomax: float

    def validate(self) -> None:
        if not (-90.0 <= self.lamin <= 90.0 and -90.0 <= self.lamax <= 90.0):
            raise ValueError("Latitude bounds must be between -90 and 90.")
        if not (-180.0 <= self.lomin <= 180.0 and -180.0 <= self.lomax <= 180.0):
            raise ValueError("Longitude bounds must be between -180 and 180.")
        if self.lamin >= self.lamax:
            raise ValueError("lamin must be less than lamax.")
        if self.lomin >= self.lomax:
            raise ValueError("lomin must be less than lomax.")

    def as_params(self) -> dict[str, float]:
        return {
            "lamin": self.lamin,
            "lomin": self.lomin,
            "lamax": self.lamax,
            "lomax": self.lomax,
        }

    @property
    def area_sq_degrees(self) -> float:
        return (self.lamax - self.lamin) * (self.lomax - self.lomin)


@dataclass(frozen=True)
class OpenSkyConfig:
    """Runtime settings loaded from the environment. Secrets stay out of code."""

    client_id: str | None
    client_secret: str | None
    bounding_box: BoundingBox
    timeout: float
    states_url: str
    token_url: str
    raw_dir: Path
    max_retries: int
    max_retry_wait: float

    @property
    def authenticated(self) -> bool:
        return self.client_id is not None and self.client_secret is not None

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        project_root: Path | None = None,
    ) -> OpenSkyConfig:
        """Build a config from process environment variables.

        ``env_file`` is loaded when provided. Existing process variables win,
        matching python-dotenv's default override behavior. Relative raw-data
        paths are resolved from ``project_root`` (the SkySafe directory).
        """
        if env_file is not None:
            load_dotenv(env_file)
        else:
            load_dotenv()

        root = project_root or project_root_path()
        client_id = _optional_env("OPENSKY_CLIENT_ID")
        client_secret = _optional_env("OPENSKY_CLIENT_SECRET")
        if (client_id is None) != (client_secret is None):
            raise OpenSkyConfigError(
                "Set both OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET, "
                "or leave both unset for anonymous access."
            )

        bounding_box = BoundingBox(
            lamin=_float_env("OPENSKY_LAMIN", DEFAULT_BOUNDING_BOX["lamin"]),
            lomin=_float_env("OPENSKY_LOMIN", DEFAULT_BOUNDING_BOX["lomin"]),
            lamax=_float_env("OPENSKY_LAMAX", DEFAULT_BOUNDING_BOX["lamax"]),
            lomax=_float_env("OPENSKY_LOMAX", DEFAULT_BOUNDING_BOX["lomax"]),
        )
        bounding_box.validate()

        timeout = _float_env("OPENSKY_TIMEOUT", DEFAULT_TIMEOUT_SECONDS)
        if timeout <= 0:
            raise OpenSkyConfigError("OPENSKY_TIMEOUT must be greater than 0.")

        max_retries = _int_env("OPENSKY_MAX_RETRIES", DEFAULT_MAX_RETRIES)
        if max_retries < 0:
            raise OpenSkyConfigError("OPENSKY_MAX_RETRIES must be 0 or greater.")

        max_retry_wait = _float_env(
            "OPENSKY_MAX_RETRY_WAIT",
            DEFAULT_MAX_RETRY_WAIT_SECONDS,
        )
        if max_retry_wait < 0:
            raise OpenSkyConfigError("OPENSKY_MAX_RETRY_WAIT must be 0 or greater.")

        raw_dir_value = os.getenv("OPENSKY_RAW_DIR", "data/raw").strip() or "data/raw"
        raw_dir = Path(raw_dir_value)
        if not raw_dir.is_absolute():
            raw_dir = root / raw_dir

        return cls(
            client_id=client_id,
            client_secret=client_secret,
            bounding_box=bounding_box,
            timeout=timeout,
            states_url=_optional_env("OPENSKY_STATES_URL") or DEFAULT_STATES_URL,
            token_url=_optional_env("OPENSKY_TOKEN_URL") or DEFAULT_TOKEN_URL,
            raw_dir=raw_dir,
            max_retries=max_retries,
            max_retry_wait=max_retry_wait,
        )


class TokenManager:
    """OAuth2 client-credentials cache. Refreshes shortly before expiry.

    OpenSky access tokens last 30 minutes. A later HTTP 401 is treated as an
    expired token and forces one refresh.
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        token_url: str,
        timeout: float,
        session: requests.Session,
        clock: Callable[[], datetime] | None = None,
        refresh_margin_seconds: int = TOKEN_REFRESH_MARGIN_SECONDS,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._token_url = token_url
        self._timeout = timeout
        self._session = session
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._refresh_margin = timedelta(seconds=refresh_margin_seconds)
        self._token: str | None = None
        self._expires_at: datetime | None = None

    def get_token(self, force_refresh: bool = False) -> str:
        now = self._clock()
        if (
            not force_refresh
            and self._token is not None
            and self._expires_at is not None
            and now < self._expires_at
        ):
            return self._token
        return self._refresh()

    def authorization_header(self, force_refresh: bool = False) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.get_token(force_refresh=force_refresh)}"}

    def _refresh(self) -> str:
        try:
            response = self._session.post(
                self._token_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                },
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=self._timeout,
            )
        except requests.Timeout as exc:
            raise OpenSkyTimeoutError(
                f"Timed out requesting an OpenSky access token after {self._timeout} seconds."
            ) from exc
        except requests.RequestException as exc:
            raise OpenSkyAuthError(
                f"Could not reach the OpenSky token endpoint: {exc}"
            ) from exc

        if response.status_code in (401, 403):
            raise OpenSkyAuthError(
                "OpenSky rejected the client credentials. "
                "Check OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET."
            )
        if response.status_code == 429:
            raise OpenSkyRateLimitError(
                "OpenSky token endpoint rate limit exceeded.",
                retry_after=_retry_after_seconds(response),
                remaining=_remaining_credits(response),
            )
        if not response.ok:
            raise OpenSkyAuthError(
                f"OpenSky token request failed with HTTP {response.status_code}."
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise OpenSkyAuthError("OpenSky token endpoint returned invalid JSON.") from exc

        token = payload.get("access_token") if isinstance(payload, dict) else None
        if not isinstance(token, str) or not token:
            raise OpenSkyAuthError("OpenSky token response did not include an access_token.")

        expires_in = payload.get("expires_in", 1800)
        try:
            expires_in_seconds = float(expires_in)
        except (TypeError, ValueError):
            expires_in_seconds = 1800.0

        self._token = token
        self._expires_at = (
            self._clock() + timedelta(seconds=expires_in_seconds) - self._refresh_margin
        )
        return token


class OpenSkyClient:
    """Fetches aircraft state vectors and writes the raw API body to disk."""

    def __init__(
        self,
        config: OpenSkyConfig | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config or OpenSkyConfig.from_env()
        self.session = session or requests.Session()
        self._sleep = sleep or time.sleep
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.last_rate_limit_remaining: int | None = None
        self._tokens: TokenManager | None = None
        if self.config.authenticated:
            assert self.config.client_id is not None
            assert self.config.client_secret is not None
            self._tokens = TokenManager(
                client_id=self.config.client_id,
                client_secret=self.config.client_secret,
                token_url=self.config.token_url,
                timeout=self.config.timeout,
                session=self.session,
                clock=self._clock,
            )

    def fetch_states(self) -> dict[str, Any]:
        """Return the current ``/states/all`` payload for the configured box."""
        response = self._request_states(self.config.bounding_box.as_params())
        self.last_rate_limit_remaining = _remaining_credits(response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise OpenSkyAPIError(
                "OpenSky returned a response that is not valid JSON.",
                status_code=response.status_code,
            ) from exc
        if not isinstance(payload, dict):
            raise OpenSkyAPIError(
                "OpenSky state response was not a JSON object.",
                status_code=response.status_code,
            )
        return payload

    def save_raw_response(
        self,
        payload: dict[str, Any],
        retrieved_at: datetime | None = None,
    ) -> Path:
        """Write the unmodified API payload to a timestamped JSON file."""
        moment = retrieved_at or self._clock()
        filename = snapshot_filename(moment)
        destination = self.config.raw_dir / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Keep the API document as-is. The timestamp lives in the filename.
        destination.write_text(serialize_raw_payload(payload), encoding="utf-8")
        logger.info("Saved raw OpenSky response to %s", destination)
        return destination

    def ingest(self) -> Path:
        """Fetch state vectors and store the raw JSON response."""
        retrieved_at = self._clock()
        payload = self.fetch_states()
        return self.save_raw_response(payload, retrieved_at=retrieved_at)

    def _request_states(self, params: dict[str, float]) -> requests.Response:
        rate_limit_attempts = 0
        refreshed_after_unauthorized = False

        while True:
            headers: dict[str, str] | None = None
            if self._tokens is not None:
                headers = self._tokens.authorization_header()

            try:
                response = self.session.get(
                    self.config.states_url,
                    params=params,
                    headers=headers,
                    timeout=self.config.timeout,
                )
            except requests.Timeout as exc:
                raise OpenSkyTimeoutError(
                    "Timed out retrieving OpenSky state vectors after "
                    f"{self.config.timeout} seconds."
                ) from exc
            except requests.RequestException as exc:
                raise OpenSkyAPIError(f"OpenSky request failed: {exc}") from exc

            if (
                response.status_code == 401
                and self._tokens is not None
                and not refreshed_after_unauthorized
            ):
                logger.info("OpenSky returned 401. Refreshing the access token.")
                self._tokens.get_token(force_refresh=True)
                refreshed_after_unauthorized = True
                continue

            if response.status_code == 401:
                raise OpenSkyAuthError("OpenSky rejected the access token.")
            if response.status_code == 403:
                raise OpenSkyAuthError(
                    "OpenSky refused access to the requested resource (HTTP 403)."
                )

            if response.status_code == 429:
                retry_after = _retry_after_seconds(response)
                remaining = _remaining_credits(response)
                self.last_rate_limit_remaining = remaining
                error = OpenSkyRateLimitError(
                    "OpenSky rate limit exceeded.",
                    retry_after=retry_after,
                    remaining=remaining,
                )
                wait = 1.0 if retry_after is None else max(0.0, retry_after)
                can_retry = (
                    rate_limit_attempts < self.config.max_retries
                    and wait <= self.config.max_retry_wait
                )
                if can_retry:
                    rate_limit_attempts += 1
                    logger.warning(
                        "OpenSky rate limit hit (remaining=%s). Retry %s of %s in %.1f seconds.",
                        remaining,
                        rate_limit_attempts,
                        self.config.max_retries,
                        wait,
                    )
                    self._sleep(wait)
                    continue
                raise error

            if not response.ok:
                detail = " ".join((response.text or "").split())[:200]
                message = f"OpenSky request failed with HTTP {response.status_code}."
                if detail:
                    message = f"{message} {detail}"
                raise OpenSkyAPIError(message, status_code=response.status_code)

            return response


def snapshot_filename(moment: datetime) -> str:
    """UTC filename shared by local files and Azure Blob snapshots."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    else:
        moment = moment.astimezone(timezone.utc)
    return moment.strftime("states_%Y%m%dT%H%M%S%fZ.json")


def serialize_raw_payload(payload: dict[str, Any]) -> str:
    """JSON text of an OpenSky response, without dropping or renaming fields."""
    return json.dumps(payload, indent=2) + "\n"


def state_vectors_to_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn an OpenSky states document into a list of named field dictionaries.

    Structural parsing only. Anomaly detection is not applied.
    """
    states = payload.get("states") or []
    if not isinstance(states, list):
        return []

    records: list[dict[str, Any]] = []
    observed_at = payload.get("time")
    for state in states:
        if not isinstance(state, list):
            continue
        record: dict[str, Any] = {
            field: state[index] if index < len(state) else None
            for index, field in enumerate(STATE_VECTOR_FIELDS)
        }
        callsign = record.get("callsign")
        if isinstance(callsign, str):
            record["callsign"] = callsign.strip() or None
        record["time"] = observed_at
        records.append(record)
    return records


def latest_raw_path(raw_dir: Path) -> Path | None:
    """Return the newest timestamped raw response in ``raw_dir``, if any."""
    if not raw_dir.is_dir():
        return None
    files = sorted(path for path in raw_dir.glob("states_*.json") if path.is_file())
    if not files:
        return None
    return files[-1]


def project_root_path() -> Path:
    """Return the SkySafe project root (parent of ``src``)."""
    return Path(__file__).resolve().parents[2]


def _optional_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise OpenSkyConfigError(f"{name} must be a number, got {raw!r}.") from exc


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise OpenSkyConfigError(f"{name} must be an integer, got {raw!r}.") from exc


def _retry_after_seconds(response: requests.Response) -> float | None:
    header = response.headers.get(RATE_LIMIT_RETRY_HEADER)
    if header is None:
        header = response.headers.get("Retry-After")
    if header is None or str(header).strip() == "":
        return None
    try:
        return float(header)
    except (TypeError, ValueError):
        return None


def _remaining_credits(response: requests.Response) -> int | None:
    header = response.headers.get(RATE_LIMIT_REMAINING_HEADER)
    if header is None or str(header).strip() == "":
        return None
    try:
        return int(header)
    except (TypeError, ValueError):
        return None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = project_root_path()
    config = OpenSkyConfig.from_env(env_file=root / ".env", project_root=root)
    client = OpenSkyClient(config=config)
    path = client.ingest()
    print(f"Saved OpenSky state vectors to {path}")


if __name__ == "__main__":
    main()
