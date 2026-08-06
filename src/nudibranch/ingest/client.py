"""A polite HTTP client for the iNaturalist v1 API.

iNaturalist is a volunteer-funded service and asks API users to keep to
roughly one request per second and to identify themselves. This client
enforces both, retries transient failures with exponential backoff, and
turns everything else into a clear exception rather than a partial result.

The clock and the HTTP session are injectable so tests can exercise rate
limiting and retry behaviour without real sleeping or real network calls.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import requests

API_BASE_URL = "https://api.inaturalist.org/v1"

# iNaturalist asks that API clients identify themselves with a contact point.
USER_AGENT = (
    "nudibranch-id/1.0 (portfolio project; "
    "https://github.com/cheryltky/nudibranch-id)"
)

# Status codes worth retrying: rate limiting plus transient server faults.
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

# iNaturalist caps per_page at 200 for observation endpoints.
MAX_PER_PAGE = 200


class INaturalistError(RuntimeError):
    """Raised when the iNaturalist API cannot be reached or returns an error."""


@dataclass(frozen=True)
class RateLimit:
    """Minimum spacing between requests, expressed as requests per second."""

    requests_per_second: float

    @property
    def min_interval_seconds(self) -> float:
        return 1.0 / self.requests_per_second


class INaturalistClient:
    """Rate-limited, retrying wrapper around the iNaturalist v1 API."""

    def __init__(
        self,
        rate_limit: RateLimit,
        *,
        max_retries: int = 4,
        timeout_seconds: int = 30,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        self._rate_limit = rate_limit
        self._max_retries = max_retries
        self._timeout = timeout_seconds
        self._session = session or requests.Session()
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request_at: float | None = None

        self._session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    def _wait_for_slot(self) -> None:
        """Sleep just long enough to honour the configured request rate."""
        if self._last_request_at is None:
            self._last_request_at = self._monotonic()
            return

        elapsed = self._monotonic() - self._last_request_at
        remaining = self._rate_limit.min_interval_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)
        self._last_request_at = self._monotonic()

    def get(self, endpoint: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """GET a JSON endpoint, retrying transient failures.

        Raises INaturalistError if every attempt fails, so callers never
        receive a silently truncated result.
        """
        url = f"{API_BASE_URL}/{endpoint.lstrip('/')}"
        last_error: str = "no attempt was made"

        for attempt in range(self._max_retries + 1):
            self._wait_for_slot()

            try:
                response = self._session.get(url, params=dict(params or {}), timeout=self._timeout)
            except requests.RequestException as exc:
                last_error = f"request failed: {exc}"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise INaturalistError(
                            f"{url} returned status 200 but the body was not valid JSON: {exc}"
                        ) from exc

                if response.status_code not in _RETRYABLE_STATUS:
                    raise INaturalistError(
                        f"{url} returned HTTP {response.status_code}: "
                        f"{response.text[:200]}"
                    )

                last_error = f"HTTP {response.status_code}"

            if attempt < self._max_retries:
                # Exponential backoff: 1s, 2s, 4s, 8s.
                self._sleep(2.0**attempt)

        raise INaturalistError(
            f"{url} failed after {self._max_retries + 1} attempts. Last error: {last_error}"
        )

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "INaturalistClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
