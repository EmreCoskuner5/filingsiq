import pytest

from filingsiq.config import (
    DEFAULT_LLM_MODEL,
    ConfigError,
    get_llm_model,
    get_sec_user_agent,
)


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


def test_llm_model_has_a_default(monkeypatch):
    monkeypatch.delenv("FILINGSIQ_LLM_MODEL", raising=False)
    assert get_llm_model() == DEFAULT_LLM_MODEL
    monkeypatch.setenv("FILINGSIQ_LLM_MODEL", "other-model")
    assert get_llm_model() == "other-model"
