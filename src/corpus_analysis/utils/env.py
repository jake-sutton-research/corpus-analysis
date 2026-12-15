"""Credential handling.

The OpenAI key is never stored in the code. It is read from the ``OPENAI_API_KEY``
environment variable, or from a ``.env`` file in the working directory (see ``.env.example``).
"""
from __future__ import annotations

import os

ENV_VAR = "OPENAI_API_KEY"


def _read_dotenv(path: str = ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return values


def get_openai_api_key() -> str:
    """Return the OpenAI key from the environment or ``.env``; raise a clear error if absent."""
    key = os.environ.get(ENV_VAR) or _read_dotenv().get(ENV_VAR)
    if not key or key == "your-openai-api-key-here":
        raise RuntimeError(
            f"{ENV_VAR} is not set. Export it in your shell or copy .env.example to .env and fill it in."
        )
    return key
