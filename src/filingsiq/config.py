"""Configuration read from environment variables."""

import os
from urllib.parse import urlsplit

from dotenv import find_dotenv, load_dotenv

DEFAULT_LLM_MODEL = "qwen3:8b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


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
    """Return the model that writes the answers."""
    return os.environ.get("FILINGSIQ_LLM_MODEL", "").strip() or DEFAULT_LLM_MODEL


def get_ollama_url() -> str:
    """Return the address of Ollama, which must be on this computer."""
    url = os.environ.get("FILINGSIQ_OLLAMA_URL", "").strip() or DEFAULT_OLLAMA_URL
    if urlsplit(url).hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ConfigError(
            f"FILINGSIQ_OLLAMA_URL is {url}, but it must be on localhost: "
            "filing text is never sent to another computer."
        )
    return url.rstrip("/")
