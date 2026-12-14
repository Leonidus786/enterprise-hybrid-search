"""Local-development / explicit single-key API boundary and bounded HTTP bodies."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import hmac
import math
import os
import re

from starlette.responses import JSONResponse

_KEY = re.compile(rb'[A-Za-z0-9_-]{32,128}\Z')
_BEARER = re.compile(rb'Bearer ([A-Za-z0-9_-]{32,128})\Z', re.IGNORECASE)
_LENGTH = re.compile(rb'[0-9]{1,20}\Z')


@dataclass(frozen=True, init=False)
class SecurityPolicy:
    """Disabled authentication is for local development only, never public binding.

    A key is hashed at initialization; repr and errors never contain credentials.
    Byte and read-time limits apply even with authentication disabled.
    """
    max_body_bytes: int
    body_read_seconds: float
    _digest: bytes | None = field(repr=False)

    def __init__(self, key: str | None = None, max_body_bytes: int = 65536,
                 body_read_seconds: float = 10.0):
        if (type(max_body_bytes) is not int
                or not 1 <= max_body_bytes <= 1048576):
            raise ValueError('invalid request body byte limit')
        if (isinstance(body_read_seconds, bool)
                or not isinstance(body_read_seconds, (int, float))
                or not math.isfinite(body_read_seconds)
                or not 0 < body_read_seconds <= 60):
            raise ValueError('invalid request body read deadline')
        digest = None
        if key is not None:
            if not isinstance(key, str) or not key.isascii() or not _KEY.fullmatch(key.encode('ascii')):
                raise ValueError('invalid API key configuration')
            digest = hashlib.sha256(key.encode('ascii')).digest()
        object.__setattr__(self, '_digest', digest)
        object.__setattr__(self, 'max_body_bytes', max_body_bytes)
        object.__setattr__(self, 'body_read_seconds', body_read_seconds)

    @property
    def auth_required(self) -> bool:
        return self._digest is not None

    def authorized(self, values: list[bytes]) -> bool:
        if not self.auth_required:
            return True
        if len(values) != 1:
            return False
        match = _BEARER.fullmatch(values[0])
        return match is not None and hmac.compare_digest(hashlib.sha256(match[1]).digest(), self._digest)


def load_security_policy() -> SecurityPolicy:
    key = os.environ.get('EHS_API_KEY')
    mode = os.environ.get('EHS_API_AUTH_MODE', 'required' if key is not None else 'disabled')
    if mode not in ('required', 'disabled'):
        raise ValueError('invalid API auth mode')
    if mode == 'required' and not key:
        raise ValueError('API authentication requires a configured key')
    if mode == 'disabled' and key is not None:
        raise ValueError('API key cannot be configured with authentication disabled')
    return SecurityPolicy(key=key)


class RequestSecurityMiddleware:
    """Authenticate before reading bodies; replay only a bounded buffered request."""
    def __init__(self, app, policy: SecurityPolicy):
        self.app = app
        self.policy = policy

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        headers = scope.get('headers', [])

        def values(name):
            return [v for k, v in headers if k.lower() == name]

        async def reject(code, detail, extra=None):
            await JSONResponse({'detail': detail}, status_code=code,
                               headers={'Cache-Control': 'no-store', **(extra or {})})(scope, receive, send)

        public = scope.get('method') == 'GET' and scope.get('path') == '/health'
        if not public and not self.policy.authorized(values(b'authorization')):
            await reject(401, 'authentication_required', {'WWW-Authenticate': 'Bearer'})
            return
        encoding = values(b'content-encoding')
        if encoding and (len(encoding) != 1 or encoding[0].lower() != b'identity'):
            await reject(415, 'unsupported_content_encoding')
            return
        lengths = values(b'content-length')
        declared = None
        if lengths:
            if len(lengths) != 1 or not _LENGTH.fullmatch(lengths[0]) or values(b'transfer-encoding'):
                await reject(400, 'invalid_content_length')
                return
            declared = int(lengths[0])
            if declared > self.policy.max_body_bytes:
                await reject(413, 'request_body_too_large')
                return
        body = bytearray()
        try:
            async with asyncio.timeout(self.policy.body_read_seconds):
                while True:
                    message = await receive()
                    if message['type'] == 'http.disconnect':
                        return
                    if message['type'] != 'http.request':
                        await reject(400, 'invalid_request_body')
                        return
                    chunk = message.get('body', b'')
                    if len(body) + len(chunk) > self.policy.max_body_bytes:
                        await reject(413, 'request_body_too_large')
                        return
                    body.extend(chunk)
                    if not message.get('more_body', False):
                        break
        except TimeoutError:
            await reject(408, 'request_body_timeout')
            return
        if declared is not None and len(body) != declared:
            await reject(400, 'invalid_content_length')
            return
        pending = True

        async def replay():
            nonlocal pending
            if pending:
                pending = False
                return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
            return await receive()

        async def no_store(message):
            if message['type'] == 'http.response.start':
                response_headers = [(k, v) for k, v in message.get('headers', []) if k.lower() != b'cache-control']
                message = {**message, 'headers': response_headers + [(b'cache-control', b'no-store')]}
            await send(message)

        await self.app(scope, replay, no_store)


def document_security(app, policy: SecurityPolicy):
    """Expose the actual middleware policy in the generated OpenAPI contract."""
    original = app.openapi

    def openapi():
        schema = original()
        if policy.auth_required:
            schema.setdefault('components', {}).setdefault('securitySchemes', {})['EHSBearer'] = {
                'type': 'http', 'scheme': 'bearer', 'description': 'Configured single API key; not a JWT.'}
        for path, methods in schema['paths'].items():
            for method, operation in methods.items():
                if method not in ('get', 'post', 'put', 'patch', 'delete', 'head', 'options', 'trace'):
                    continue
                responses = operation.setdefault('responses', {})
                codes = {'400': 'Invalid request framing', '408': 'Request body read deadline exceeded',
                         '413': 'Request body too large', '415': 'Unsupported content encoding'}
                if policy.auth_required and (path, method) != ('/health', 'get'):
                    operation['security'] = [{'EHSBearer': []}]
                    codes['401'] = 'Authentication required'
                for code, desc in codes.items():
                    responses.setdefault(code, {'description': desc, 'content': {'application/json': {
                        'schema': {'type': 'object', 'required': ['detail'], 'properties': {'detail': {'type': 'string'}}}}}})
                if path == '/v1/answer' and method == 'post':
                    responses['413']['description'] = 'Request body or prompt budget exceeded'
        return schema

    app.openapi = openapi
