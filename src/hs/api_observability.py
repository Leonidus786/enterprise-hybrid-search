"""Request-scoped HTTP correlation and allowlisted access events (no body logging)."""
import json
import logging
from time import perf_counter
from uuid import uuid4

from starlette.responses import JSONResponse

# Inherit Uvicorn's configured error logger handler; events are INFO JSON messages.
logger = logging.getLogger('uvicorn.error.ehs_http')
KNOWN_PATHS = frozenset(('/health', '/ready', '/v1/search', '/v1/compare',
                         '/v1/answer', '/openapi.json', '/docs', '/redoc',
                         '/docs/oauth2-redirect'))
KNOWN_METHODS = frozenset(('GET', 'POST', 'HEAD', 'OPTIONS', 'PUT', 'PATCH', 'DELETE'))


class RequestObservabilityMiddleware:
    """Pure ASGI middleware: never consumes request bodies or trusts incoming IDs."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        scope.setdefault('state', {})['request_id'] = request_id
        path = scope.get('path')
        route = path if path in KNOWN_PATHS else 'other'
        method = scope.get('method')
        method = method if method in KNOWN_METHODS else 'OTHER'
        started = perf_counter()
        status = None
        completed = False
        outcome = 'interrupted'

        async def send_observed(message):
            nonlocal status, completed
            if message['type'] == 'http.response.start':
                status = message['status']
                headers = [(k, v) for k, v in message.get('headers', [])
                           if k.lower() != b'x-request-id']
                headers.append((b'x-request-id', request_id.encode('ascii')))
                message = {**message, 'headers': headers}
            await send(message)
            if message['type'] == 'http.response.body' and not message.get('more_body', False):
                completed = True

        try:
            await self.app(scope, receive, send_observed)
            outcome = 'completed' if completed else 'interrupted'
        except Exception:
            # Do not expose arbitrary exception strings or tracebacks in access events.
            outcome = 'internal_error'
            if status is not None:
                # Headers already emitted: cannot safely send a second response.
                raise
            await JSONResponse({'detail': 'internal_error'}, status_code=500)(
                scope, receive, send_observed)
        finally:
            event = {'event': 'http_request', 'request_id': request_id,
                     'method': method, 'route': route, 'status_code': status,
                     'duration_ms': round((perf_counter() - started) * 1000, 3),
                     'outcome': outcome, 'response_completed': completed}
            logger.info('%s', json.dumps(event, separators=(',', ':'), allow_nan=False))
