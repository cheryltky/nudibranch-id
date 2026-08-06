"""Tests for rate limiting and retry behaviour.

The clock and sleep function are injected so these run instantly and
assert on the delays requested rather than on wall-clock time.
"""

from __future__ import annotations

import pytest
import requests
import responses

from nudibranch.ingest.client import (
    API_BASE_URL,
    USER_AGENT,
    INaturalistClient,
    INaturalistError,
    RateLimit,
)


class FakeClock:
    """A monotonic clock that only advances when sleep is called."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def build_client(clock: FakeClock, **kwargs) -> INaturalistClient:
    return INaturalistClient(
        RateLimit(requests_per_second=1.0),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        **kwargs,
    )


@responses.activate
def test_successful_request_returns_parsed_json(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={"total_results": 7})

    assert build_client(clock).get("observations") == {"total_results": 7}


@responses.activate
def test_client_identifies_itself(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={})

    build_client(clock).get("observations")

    assert responses.calls[0].request.headers["User-Agent"] == USER_AGENT


@responses.activate
def test_consecutive_requests_are_spaced_to_the_rate_limit(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={})

    client = build_client(clock)
    client.get("observations")
    client.get("observations")

    # One second per request at 1 rps; the first request does not wait.
    assert clock.sleeps == [pytest.approx(1.0)]


@responses.activate
def test_rate_limit_respects_a_slower_configured_rate(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={})

    client = INaturalistClient(
        RateLimit(requests_per_second=0.5), sleep=clock.sleep, monotonic=clock.monotonic
    )
    client.get("observations")
    client.get("observations")

    assert clock.sleeps == [pytest.approx(2.0)]


@responses.activate
def test_retries_then_succeeds_on_a_transient_error(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", status=503)
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={"ok": True})

    assert build_client(clock).get("observations") == {"ok": True}
    assert len(responses.calls) == 2


@responses.activate
def test_backoff_grows_exponentially(clock):
    for _ in range(3):
        responses.add(responses.GET, f"{API_BASE_URL}/observations", status=429)
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={})

    build_client(clock).get("observations")

    # Backoff of 1, 2 then 4 seconds. No additional rate-limit sleeps appear
    # because each backoff already exceeds the one-second minimum spacing.
    assert clock.sleeps == pytest.approx([1.0, 2.0, 4.0])


@responses.activate
def test_gives_up_after_max_retries(clock):
    for _ in range(3):
        responses.add(responses.GET, f"{API_BASE_URL}/observations", status=500)

    with pytest.raises(INaturalistError, match="failed after 3 attempts"):
        build_client(clock, max_retries=2).get("observations")


@responses.activate
def test_non_retryable_status_fails_immediately(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", status=404, body="missing")

    with pytest.raises(INaturalistError, match="HTTP 404"):
        build_client(clock).get("observations")

    assert len(responses.calls) == 1


@responses.activate
def test_invalid_json_is_reported_clearly(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", body="not json", status=200)

    with pytest.raises(INaturalistError, match="not valid JSON"):
        build_client(clock).get("observations")


@responses.activate
def test_connection_errors_are_retried(clock):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", body=requests.ConnectionError("down"))
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={"ok": True})

    assert build_client(clock).get("observations") == {"ok": True}


def test_invalid_construction_arguments_are_rejected(clock):
    with pytest.raises(ValueError, match="max_retries"):
        build_client(clock, max_retries=-1)
    with pytest.raises(ValueError, match="timeout_seconds"):
        build_client(clock, timeout_seconds=0)
