import httpx
import pytest

from filingsiq.sec.client import MAX_ATTEMPTS, SecClient, SecClientError

URL = "https://data.sec.gov/test"


class FakeTime:
    """A clock that only moves when someone sleeps, so tests never wait."""

    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(outcomes, fake_time):
    """Client whose requests consume `outcomes`: responses or exceptions."""
    requests = []
    remaining = iter(outcomes)

    def handler(request):
        requests.append(request)
        outcome = next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    client = SecClient(
        "Test test@test.invalid",
        transport=httpx.MockTransport(handler),
        sleep=fake_time.sleep,
        clock=fake_time.clock,
    )
    return client, requests


def test_sends_user_agent():
    client, requests = make_client([httpx.Response(200)], FakeTime())
    client.get(URL)
    assert requests[0].headers["User-Agent"] == "Test test@test.invalid"


@pytest.mark.parametrize(
    "failure",
    [httpx.Response(429), httpx.Response(503), httpx.ReadTimeout("slow")],
    ids=["429", "503", "timeout"],
)
def test_retries_temporary_failure(failure):
    client, requests = make_client([failure, httpx.Response(200, text="ok")], FakeTime())
    assert client.get(URL).text == "ok"
    assert len(requests) == 2


def test_backoff_grows_then_gives_up():
    fake_time = FakeTime()
    client, requests = make_client([httpx.Response(503)] * MAX_ATTEMPTS, fake_time)
    with pytest.raises(SecClientError, match="after 4 attempts: HTTP 503"):
        client.get(URL)
    assert len(requests) == MAX_ATTEMPTS
    assert fake_time.sleeps == [1, 2, 4]


def test_honors_retry_after():
    fake_time = FakeTime()
    limited = httpx.Response(429, headers={"Retry-After": "30"})
    client, _ = make_client([limited, httpx.Response(200)], fake_time)
    client.get(URL)
    assert fake_time.sleeps == [30]


def test_gives_up_when_retry_after_is_too_long():
    fake_time = FakeTime()
    limited = httpx.Response(429, headers={"Retry-After": "600"})
    client, _ = make_client([limited], fake_time)
    with pytest.raises(SecClientError, match="wait 600s"):
        client.get(URL)
    assert fake_time.sleeps == []


@pytest.mark.parametrize("status", [403, 404])
def test_permanent_failure_is_not_retried(status):
    client, requests = make_client([httpx.Response(status)], FakeTime())
    with pytest.raises(SecClientError, match=str(status)):
        client.get(URL)
    assert len(requests) == 1


def test_consecutive_requests_are_spaced():
    fake_time = FakeTime()
    client, _ = make_client([httpx.Response(200) for _ in range(3)], fake_time)
    for _ in range(3):
        client.get(URL)
    assert fake_time.sleeps == pytest.approx([0.2, 0.2])
