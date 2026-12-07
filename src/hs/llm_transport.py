"""Narrow transport exception translation at the vendor adapter boundary.

HTTPX is supplied by the optional provider SDKs; importing the core contracts
requires neither HTTPX nor a vendor SDK. Do not classify arbitrary OS errors
or local protocol/programming errors as recoverable provider outages.
"""
from __future__ import annotations

import socket

from .llm import LLMProviderUnavailableError, LLMTimeoutError

try:
    import httpx
except ImportError:  # provider extras are optional
    httpx = None

_TIMEOUT_ERRORS = (TimeoutError,)
_CONNECTION_ERRORS = (ConnectionError, socket.gaierror, socket.herror)
if httpx is not None:
    _TIMEOUT_ERRORS += (httpx.TimeoutException,)
    _CONNECTION_ERRORS += (httpx.NetworkError, httpx.RemoteProtocolError)

TRANSPORT_ERRORS = _TIMEOUT_ERRORS + _CONNECTION_ERRORS


def normalize_transport_error(exc: Exception, *, operation: str) -> LLMTimeoutError | LLMProviderUnavailableError:
    """Return a typed failure without including raw URLs, headers or error text."""
    if isinstance(exc, _TIMEOUT_ERRORS):
        return LLMTimeoutError(f"{operation} timed out ({type(exc).__name__}).")
    if isinstance(exc, _CONNECTION_ERRORS):
        return LLMProviderUnavailableError(f"{operation} connection failed ({type(exc).__name__}).")
    raise TypeError("not a recognized transport exception")
