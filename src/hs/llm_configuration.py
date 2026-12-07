"""Minimal provider secret loading; never expose credentials in evaluation logs."""
from __future__ import annotations

import os
from pathlib import Path

_KEYS = ("GROQ_API_KEY", "GEMINI_API_KEY")


def load_provider_env(key: str, env_file: str | Path = ".env") -> bool:
    """Load one allowed key without overriding a nonblank process value."""
    if key not in _KEYS:
        raise ValueError("unsupported provider environment key")
    if os.environ.get(key, "").strip():
        return True
    path = Path(env_file)
    if not path.is_file():
        return False
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, separator, value = line.partition("=")
        if not separator or name.strip() != key:
            continue
        value = value.strip()
        if value.startswith(("'", '"')):
            end = value.find(value[0], 1)
            if end < 0 or (value[end + 1:].strip() and not value[end + 1:].strip().startswith("#")):
                continue
            value = value[1:end]
        else:
            value = value.split(" #", 1)[0].rstrip()
        if value.strip():
            os.environ[key] = value
            return True
    return False


def redact_provider_secrets(message: str) -> str:
    """Redact configured raw secrets, longest first for overlapping values."""
    values = sorted({os.environ[k] for k in _KEYS if os.environ.get(k, "").strip()}, key=len, reverse=True)
    for value in values:
        message = message.replace(value, "[REDACTED]")
    return message
