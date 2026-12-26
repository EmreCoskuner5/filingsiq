"""HTTP client for SEC EDGAR with timeouts, retries and rate limiting."""

import logging
import time
from collections.abc import Callable

import httpx

logger = logging.getLogger(__name__)

# SEC allows at most 10 requests per second. Staying at half leaves headroom.
MAX_REQUESTS_PER_SECOND = 5
MAX_ATTEMPTS = 4
MAX_RETRY_AFTER_SECONDS = 60
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
TIMEOUT = httpx.Timeout(30, connect=10)


class SecClientError(RuntimeError):
    """A request to the SEC failed and will not be retried further."""


class SecClient:
    """Synchronous SEC client. Not thread-safe: the rate limit is per instance.

    `transport`, `sleep` and `clock` exist so tests can run without a network
    and without really waiting.
    """

    def __init__(
        self,
        user_agent: str,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._http = httpx.Client(
            headers={"User-Agent": user_agent}, timeout=TIMEOUT, transport=transport
        )
        self._sleep = sleep
        self._clock = clock
        self._next_request_at = 0.0

    def __enter__(self) -> "SecClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._http.close()

    def get(self, url: str) -> httpx.Response:
        """GET a URL, retrying temporary failures with exponential backoff."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._wait_for_rate_limit()
            delay = 2.0 ** (attempt - 1)  # 1s, 2s, 4s
            try:
                response = self._http.get(url)
            except httpx.TransportError as exc:  # timeouts and connection errors
                problem = repr(exc)
            else:
                if response.is_success:
                    return response
                problem = f"HTTP {response.status_code}"
                if response.status_code == 403:
                    problem += " (check SEC_USER_AGENT, or the rate limit was exceeded)"
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    raise SecClientError(f"GET {url} failed: {problem}")
                retry_after = _retry_after_seconds(response)
                if retry_after > MAX_RETRY_AFTER_SECONDS:
                    raise SecClientError(
                        f"GET {url} failed: {problem}, SEC asked to wait {retry_after}s"
                    )
                delay = max(delay, retry_after)

            if attempt < MAX_ATTEMPTS:
                logger.warning(
                    "GET %s: %s, attempt %d/%d, retrying in %.0fs",
                    url, problem, attempt, MAX_ATTEMPTS, delay,
                )
                self._sleep(delay)

        raise SecClientError(f"GET {url} failed after {MAX_ATTEMPTS} attempts: {problem}")

    def _wait_for_rate_limit(self) -> None:
        """Space request starts evenly. Retries count as requests too."""
        wait = self._next_request_at - self._clock()
        if wait > 0:
            self._sleep(wait)
        self._next_request_at = self._clock() + 1 / MAX_REQUESTS_PER_SECOND


def _retry_after_seconds(response: httpx.Response) -> int:
    """Read Retry-After in seconds. The rarer HTTP-date form is ignored."""
    value = response.headers.get("Retry-After", "")
    return int(value) if value.isascii() and value.isdigit() else 0
