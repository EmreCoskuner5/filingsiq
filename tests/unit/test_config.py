import pytest

from filingsiq.config import ConfigError, get_sec_user_agent


@pytest.mark.parametrize("value", [None, "  ", "Your Name your.email@example.com"])
def test_missing_or_placeholder_user_agent_is_rejected(monkeypatch, value):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    if value is not None:
        monkeypatch.setenv("SEC_USER_AGENT", value)
    with pytest.raises(ConfigError):
        get_sec_user_agent()


def test_user_agent_is_read_from_environment(monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Test test@test.invalid")
    assert get_sec_user_agent() == "Test test@test.invalid"
