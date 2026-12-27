"""Configuration read from environment variables."""

import os

from dotenv import find_dotenv, load_dotenv

DEFAULT_LLM_MODEL = "claude-haiku-5-5"


class ConfigError(RuntimeError):
    """A required setting is missing or still has its placeholder value."""


def load_env_file() -> None:
    """Load the nearest .env file, without overriding variables already set."""
    load_dotenv(find_dotenv(usecwd=True))


def get_sec_user_agent() -> str:
    """Return the User-Agent that identifies us to the SEC."""
    value = os.environ.get("SEC_USER_AGENT", "").strip()
    if not value or "example.com" in value:
        raise ConfigError(
            "Set SEC_USER_AGENT to your name and contact email. "
            "See .env.example for the format."
        )
    return value


def get_llm_model() -> str:
    """Return the Claude model that writes the answers."""
    return os.environ.get("FILINGSIQ_LLM_MODEL", "").strip() or DEFAULT_LLM_MODEL
