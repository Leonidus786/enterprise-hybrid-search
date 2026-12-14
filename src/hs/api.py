"""Phase 5D API: snapshot-backed retrieval and opt-in grounded answers."""
from contextlib import asynccontextmanager
import logging
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .api_execution import (ExecutionBusyError, ExecutionDeadlineError, ExecutionLane,
                            ExecutionLimits)
from .api_observability import RequestObservabilityMiddleware
from .api_security import RequestSecurityMiddleware, SecurityPolicy, load_security_policy, document_security
from .api_retrieval import (CompareRequest, CompareResult, RetrievalService,
                            SearchRequest, SearchResult, load_configured_service)

from .api_answer import (AnswerBusyError, AnswerRequest, AnswerResult, AnswerService,
                         load_configured_answer_service)
from .citation_validation import CitationValidationError
from .llm import (LLMError, LLMProviderResponseError, LLMTimeoutError)
from .rag import RAGResponseValidationError
from .token_budget import TokenBudgetExceededError

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    status: Literal['ok'] = 'ok'
    service: Literal['enterprise-hybrid-search'] = 'enterprise-hybrid-search'


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    ready: Literal[False] = False
    reason: Literal['lifespan_not_started', 'backend_not_configured', 'backend_initialization_failed']


class RetrievalReady(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    ready: Literal[True] = True
    scope: Literal['retrieval'] = 'retrieval'
    index_id: str
    rag_ready: bool = False


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')
    detail: str


def create_app(service_factory: Callable[[], RetrievalService | None] = load_configured_service,
               *, answer_factory: Callable[[RetrievalService], AnswerService | None] = load_configured_answer_service,
               execution_limits: ExecutionLimits = ExecutionLimits(),
               security_policy: SecurityPolicy | None = None) -> FastAPI:
    policy = security_policy if security_policy is not None else load_security_policy()
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started = False
        app.state.service = None
        app.state.answer_service = None
        app.state.initialization_failed = False
        try:
            service = service_factory()
            if service is not None and not isinstance(service, RetrievalService):
                raise TypeError('invalid retrieval service')
            app.state.service = service
        except Exception as exc:
            # Avoid exposing file paths, model credentials or exception text.
            logger.error('retrieval initialization failed: %s', type(exc).__name__)
            app.state.initialization_failed = True
        if app.state.service is not None:
            try:
                answer_service = answer_factory(app.state.service)
                if answer_service is not None and (
                    not isinstance(answer_service, AnswerService)
                    or answer_service.retrieval is not app.state.service
                ):
                    raise TypeError('invalid answer service')
                app.state.answer_service = answer_service
            except Exception as exc:
                logger.error('answer initialization failed: %s', type(exc).__name__)
        app.state.retrieval_lane = ExecutionLane('ehs-retrieval', execution_limits.retrieval_seconds)
        app.state.answer_lane = ExecutionLane('ehs-answer', execution_limits.answer_seconds)
        app.state.started = True
        try:
            yield
        finally:
            app.state.started = False
            await app.state.answer_lane.close()
            await app.state.retrieval_lane.close()
            app.state.service = None
            app.state.answer_service = None
            app.state.initialization_failed = False

    app = FastAPI(title='Enterprise Hybrid Search API', version='0.3.0',
                  description='Snapshot-backed retrieval and opt-in grounded answers. RAG readiness is configuration-only; scientific acceptance remains open.',
                  lifespan=lifespan)
    app.state.started = False
    app.state.service = None
    app.state.answer_service = None
    app.state.initialization_failed = False

    @app.get('/health', response_model=HealthResponse, tags=['operations'])
    async def health(response: Response) -> HealthResponse:
        response.headers['Cache-Control'] = 'no-store'
        return HealthResponse()

    @app.get('/ready', response_model=RetrievalReady,
             responses={503: {'model': ReadinessResponse}}, tags=['operations'])
    async def ready(request: Request, response: Response):
        state = request.app.state
        response.headers['Cache-Control'] = 'no-store'
        if state.started and state.service is not None:
            return RetrievalReady(index_id=state.service.index_id, rag_ready=state.answer_service is not None)
        reason = ('lifespan_not_started' if not state.started else
                  'backend_initialization_failed' if state.initialization_failed else 'backend_not_configured')
        return JSONResponse(status_code=503, content=ReadinessResponse(reason=reason).model_dump(),
                            headers={'Cache-Control': 'no-store'})

    def get_service(request: Request) -> RetrievalService:
        if not request.app.state.started or request.app.state.service is None:
            raise HTTPException(status_code=503, detail='retrieval_backend_unavailable')
        return request.app.state.service

    @app.post('/v1/search', response_model=SearchResult, tags=['retrieval'],
              responses={503: {'model': ErrorResponse}, 504: {'model': ErrorResponse},
                         500: {'model': ErrorResponse}})
    async def search(body: SearchRequest, request: Request):
        service = get_service(request)
        try:
            return await request.app.state.retrieval_lane.run(lambda: service.search(body))
        except ExecutionBusyError:
            raise HTTPException(status_code=503, detail='retrieval_busy') from None
        except ExecutionDeadlineError:
            raise HTTPException(status_code=504, detail='service_deadline_exceeded') from None
        except Exception as exc:
            logger.error('retrieval search failed: %s', type(exc).__name__)
            raise HTTPException(status_code=500, detail='retrieval_failed') from None

    @app.post('/v1/compare', response_model=CompareResult, tags=['retrieval'],
              responses={503: {'model': ErrorResponse}, 504: {'model': ErrorResponse},
                         500: {'model': ErrorResponse}})
    async def compare(body: CompareRequest, request: Request):
        service = get_service(request)
        try:
            return await request.app.state.retrieval_lane.run(lambda: service.compare(body))
        except ExecutionBusyError:
            raise HTTPException(status_code=503, detail='retrieval_busy') from None
        except ExecutionDeadlineError:
            raise HTTPException(status_code=504, detail='service_deadline_exceeded') from None
        except Exception as exc:
            logger.error('retrieval comparison failed: %s', type(exc).__name__)
            raise HTTPException(status_code=500, detail='retrieval_failed') from None

    @app.post('/v1/answer', response_model=AnswerResult, tags=['rag'],
              responses={413: {'model': ErrorResponse}, 502: {'model': ErrorResponse},
                         503: {'model': ErrorResponse}, 504: {'model': ErrorResponse},
                         500: {'model': ErrorResponse}})
    async def answer(body: AnswerRequest, request: Request, response: Response):
        response.headers['Cache-Control'] = 'no-store'
        get_service(request)
        service = request.app.state.answer_service
        if service is None:
            raise HTTPException(status_code=503, detail='rag_backend_unavailable')
        try:
            return await request.app.state.answer_lane.run(lambda: service.answer(body))
        except ExecutionDeadlineError:
            raise HTTPException(status_code=504, detail='service_deadline_exceeded') from None
        except TokenBudgetExceededError:
            raise HTTPException(status_code=413, detail='prompt_budget_exceeded') from None
        except (AnswerBusyError, ExecutionBusyError):
            raise HTTPException(status_code=503, detail='rag_busy') from None
        except LLMTimeoutError:
            raise HTTPException(status_code=504, detail='provider_timeout') from None
        except (LLMProviderResponseError, RAGResponseValidationError, CitationValidationError):
            raise HTTPException(status_code=502, detail='invalid_provider_response') from None
        except LLMError:
            raise HTTPException(status_code=503, detail='provider_unavailable') from None
        except Exception as exc:
            logger.error('answer failed: %s', type(exc).__name__)
            raise HTTPException(status_code=500, detail='answer_failed') from None

    document_security(app, policy)
    app.add_middleware(RequestSecurityMiddleware, policy=policy)
    app.add_middleware(RequestObservabilityMiddleware)
    return app
